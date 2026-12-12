"""Agent loop for an open model over the MCP tool server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from plami.agent.prompts import MCP_SERVER_PATH, build_prompt, compaction_prompt, guide, toolset
from plami.tools import toolsets

EPISODE_OVER = "EPISODE OVER"
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
JSON_CALL_RE = re.compile(r"\{.*\}", re.S)
XML_FUNC_RE = re.compile(r"<function=([\w\-]+)>(.*?)</function>", re.S)
XML_PARAM_RE = re.compile(r"<parameter=([\w\-]+)>(.*?)</parameter>", re.S)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def cast_value(raw: str, prop_schema: dict | None):
    """Cast an XML parameter string to the type the tool schema declares (number, integer, boolean, array, object)."""
    s = raw.strip()
    t = (prop_schema or {}).get("type")
    try:
        if t == "number":
            return float(s)
        if t == "integer":
            return int(float(s))
        if t == "boolean":
            return s.lower() in ("true", "1", "yes")
        if t in ("array", "object"):
            return json.loads(s)
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def parse_tool_calls(text: str, schemas: dict) -> list[tuple[str, str, dict]]:
    """Both forms inside <tool_call>…</tool_call>."""
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        body = m.group(1)
        xml = XML_FUNC_RE.search(body)
        if xml:
            name, props = xml.group(1), (schemas.get(xml.group(1)) or {}).get("properties", {})
            args = {k: cast_value(v, props.get(k)) for k, v in XML_PARAM_RE.findall(xml.group(2))}
            calls.append((f"call_{uuid.uuid4().hex[:8]}", name, args))
            continue
        j = JSON_CALL_RE.search(body)
        if j:
            try:
                d = json.loads(j.group(0))
                args = d.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append(
                    (f"call_{uuid.uuid4().hex[:8]}", d.get("name", ""), args if isinstance(args, dict) else None)
                )
            except json.JSONDecodeError:
                pass
    return calls


def _schema(t):
    return getattr(t, "inputSchema", None) or getattr(t, "input_schema", None) or {"type": "object", "properties": {}}


def _mime(b):
    return getattr(b, "mimeType", None) or getattr(b, "mime_type", None) or "image/jpeg"


def mcp_to_openai_tools(tools):
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": _schema(t)}}
        for t in tools
    ]


def split_blocks(blocks):
    """MCP result blocks → (text for the tool message, content parts carrying the images for a user message)."""
    texts, parts = [], []
    for b in blocks:
        if b.type == "text":
            texts.append(b.text)
        elif b.type == "image":
            label = texts[-1] if texts and texts[-1].startswith("view:") else _mime(b)
            parts.append({"type": "text", "text": label})
            parts.append({"type": "image_url", "image_url": {"url": f"data:{_mime(b)};base64,{b.data}"}})
    return "\n".join(texts), parts


def n_images(m):
    return sum(p.get("type") == "image_url" for p in m["content"]) if isinstance(m.get("content"), list) else 0


def prune_images(messages, keep, batch):
    """Keep at most `keep` IMAGES in context (the newest), older image-carrying messages become a placeholder."""
    n = sum(n_images(m) for m in messages)
    if n <= keep + batch:
        return 0
    seen, pruned = 0, 0
    for m in reversed(messages):
        k = n_images(m)
        if not k:
            continue
        if seen + k > keep:
            m["content"] = [{"type": "text", "text": "[earlier images removed from context]"}]
            pruned += 1
        else:
            seen += k
    return pruned


COMPACT_HEADER = (
    "Your context is being compacted. Write a summary of this conversation so far, for yourself: you will "
    "continue the task from this summary alone, together with the system prompt, the task prompt and the last "
    "few turns. Use these sections: Task; What happened so far; Current state; Plan. Do not call any tool now. "
    "Then apply the instructions below.\n\n"
)


def compact(model, messages, keep_turns):
    """Replace the history by a model-written summary (the composed compaction prompt)."""
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    cut = starts[-keep_turns] if len(starts) > keep_turns else len(messages)
    head, tail = messages[:cut], messages[cut:]
    summary, _, usage = model.generate(
        head + [{"role": "user", "content": COMPACT_HEADER + compaction_prompt()}], tools=None
    )
    note = (
        "Context was compacted. Summary of the conversation so far, written by you:\n\n"
        + summary.strip()
        + "\n\nContinue the task from here. Before the next physical action, observe and call get_proprio, and reconcile "
        "them with the summary; when they disagree, trust the fresh observations."
    )
    return messages[:2] + [{"role": "user", "content": note}] + tail, summary, usage


class Model:
    """One interface over the two backends: generate(messages, tools) -> (text, [(id, name, args)], usage)."""

    def __init__(self, a):
        self.a = a
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(a.model)
        if a.backend == "server":
            from openai import OpenAI

            self.client = OpenAI(
                base_url=a.api_base, api_key="none", timeout=max(900, a.max_tokens // 4), max_retries=0
            )
        else:
            from vllm import LLM, SamplingParams

            self.llm = LLM(
                model=a.model,
                tensor_parallel_size=a.tp,
                max_model_len=a.max_model_len,
                enable_prefix_caching=True,
                limit_mm_per_prompt={"image": a.max_images},
                gpu_memory_utilization=a.gpu_mem,
                trust_remote_code=True,
                enforce_eager=a.enforce_eager,
            )
            print("VLLM_READY", flush=True)
            self.sp = SamplingParams(temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens)

    def generate(self, messages, tools):
        a = self.a
        if a.backend == "server":
            resp = self.client.chat.completions.create(
                model=a.model,
                messages=messages,
                **({"tools": tools, "tool_choice": "auto"} if tools else {}),
                temperature=a.temperature,
                top_p=0.95,
                max_tokens=a.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": a.thinking}},
            )
            msg = resp.choices[0].message
            calls = []
            for tc in msg.tool_calls or []:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                calls.append((tc.id, tc.function.name, args if isinstance(args, dict) else None))
            text, n_think = self._strip_think(msg.content or "")
            if not calls and tools:
                schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
                calls = parse_tool_calls(THINK_RE.sub("", text), schemas)
                if calls:
                    text = TOOL_CALL_RE.sub("", text).strip()
            usage = resp.usage.model_dump() if resp.usage else {}
            usage["finish_reason"] = resp.choices[0].finish_reason
            usage["thinking_tokens"] = n_think
            return text, calls, usage
        out = self.llm.chat(
            messages, self.sp, tools=tools, chat_template_kwargs={"enable_thinking": a.thinking}, use_tqdm=False
        )[0]
        text, n_think = self._strip_think(out.outputs[0].text)
        usage = {
            "prompt_tokens": len(out.prompt_token_ids or []),
            "completion_tokens": len(out.outputs[0].token_ids),
            "finish_reason": out.outputs[0].finish_reason,
            "thinking_tokens": n_think,
        }
        if not tools:
            return text.strip(), [], usage
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        calls = parse_tool_calls(text, schemas)
        return TOOL_CALL_RE.sub("", text).strip(), calls, usage

    def _strip_think(self, raw):
        """The text without its think block, and the block's token count."""
        m = THINK_RE.search(raw)
        if m:
            return THINK_RE.sub("", raw), len(self.tok.encode(m.group(0), add_special_tokens=False))
        if "</think>" in raw:
            think, text = raw.split("</think>", 1)
            return text.lstrip(), len(self.tok.encode(think, add_special_tokens=False))
        return raw, 0

    def assistant_message(self, text, calls):
        if not calls:
            return {"role": "assistant", "content": text}
        enc = (lambda d: json.dumps(d)) if self.a.backend == "server" else (lambda d: d)
        return {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {"id": i, "type": "function", "function": {"name": n, "arguments": enc(args or {})}}
                for i, n, args in calls
            ],
        }


def wait_policy(spec_json, timeout_s=600):
    """Wait until the policy server accepts connections before the first turn."""
    if not spec_json:
        return
    import socket

    spec = json.loads(spec_json)
    host, port = spec.get("host", "localhost"), int(spec.get("port", 10086))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection((host, port), timeout=2):
                print(f"policy server reachable at {host}:{port} after {time.time() - t0:.0f} s", flush=True)
                return
        except OSError:
            time.sleep(5)
    print(
        f"policy server at {host}:{port} not reachable after {timeout_s} s; continuing (run_policy will report unavailable)",
        flush=True,
    )


EXIT = {"episode_over": 0, "turn_cap": 3, "wall_cap": 4, "error": 1}


async def run(a):
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "agent.jsonl"), "a")
    shots = os.path.join(a.out, "screenshots")
    os.makedirs(shots, exist_ok=True)
    iface = toolsets.interface_dir(toolset())
    env = {**os.environ, "PLAMI_BASE_PORT": str(a.base_port), "PLAMI_INTERFACE": iface, "PLAMI_SHOTS_DIR": shots}
    params = StdioServerParameters(command=a.tools_python, args=[MCP_SERVER_PATH, "--interface", iface], env=env)
    for name, text in (
        ("guide.md", guide()),
        ("prompt.txt", build_prompt(a.language)),
        ("compaction_prompt.txt", COMPACT_HEADER + compaction_prompt()),
    ):
        open(os.path.join(a.out, name), "w").write(text)
    json.dump(vars(a), open(os.path.join(a.out, "loop.json"), "w"), indent=1)
    model = Model(a)
    wait_policy(os.environ.get("PLAMI_POLICY"))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        oa_tools = mcp_to_openai_tools(tools)
        messages = [{"role": "system", "content": guide()}, {"role": "user", "content": build_prompt(a.language)}]
        t_start, turns, over, ended = time.time(), 0, False, None
        cap = lambda: (time.time() - t_start) >= a.max_minutes * 60
        while not over and turns < a.max_turns and not cap():
            turns += 1
            t0 = time.time()
            for attempt in range(3):
                try:
                    text, calls, usage = await asyncio.get_event_loop().run_in_executor(
                        None, model.generate, messages, oa_tools
                    )
                    break
                except Exception as e:
                    print(f"model call failed (attempt {attempt + 1}): {e}", flush=True)
                    await asyncio.sleep(30)
            else:
                ended = "error"
                break
            messages.append(model.assistant_message(text, calls))
            row = {
                "turn": turns,
                "t": round(t0 - t_start, 1),
                "t_epoch": round(t0, 1),
                "model_s": round(time.time() - t0, 2),
                "text": text[:4000],
                "usage": usage,
                "calls": [],
            }
            try:
                if not calls:
                    cut = (usage or {}).get("finish_reason") == "length"
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your answer was cut at the token limit: answer shorter and continue with a tool call."
                                if cut
                                else "Continue with a tool call."
                            )
                            + " When the task is done, call end_episode.",
                        }
                    )
                for cid, name, args in calls:
                    t1 = time.time()
                    if cap():
                        break
                    if args is None:
                        rtext, images = "the arguments were not valid JSON; send the call again with a JSON object", []
                    else:
                        res = await session.call_tool(name, args)
                        rtext, images = split_blocks(res.content)
                    messages.append(
                        {"role": "tool", "tool_call_id": cid, "name": name, "content": rtext or "(no text)"}
                    )
                    if images:
                        messages.append(
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": f"Images returned by {name}:"}, *images],
                            }
                        )
                    row["calls"].append(
                        {
                            "tool": name,
                            "args": args,
                            "tool_s": round(time.time() - t1, 2),
                            "images": sum(p["type"] == "image_url" for p in images),
                            "result": rtext,
                        }
                    )
                    if EPISODE_OVER in rtext:
                        over = True
                if a.keep_images > 0:
                    prune_images(messages, a.keep_images, a.prune_batch)
                if a.compact_at > 0 and (usage or {}).get("prompt_tokens", 0) > a.compact_at and not over:
                    t2 = time.time()
                    n_before = len(messages)
                    messages, summary, cusage = compact(model, messages, a.compact_keep_turns)
                    turns += 1
                    row["compaction"] = {
                        "prompt_tokens_before": usage["prompt_tokens"],
                        "messages_before": n_before,
                        "messages_after": len(messages),
                        "model_s": round(time.time() - t2, 2),
                        "usage": cusage,
                        "summary": summary,
                    }
            finally:
                log.write(json.dumps(row) + "\n")
                log.flush()
        ended = ended or ("episode_over" if over else "turn_cap" if turns >= a.max_turns else "wall_cap")
        json.dump(
            {"turns": turns, "wall_s": round(time.time() - t_start, 1), "ended": ended},
            open(os.path.join(a.out, "agent_summary.json"), "w"),
            indent=1,
        )
        print(f"loop ended: {ended} after {turns} turns", flush=True)
        return EXIT[ended]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--language", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-port", type=int, default=8100)
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--backend", choices=["offline", "server"], default="offline")
    p.add_argument("--api-base", default=os.environ.get("VLLM_API_BASE", "http://localhost:8000/v1"))
    p.add_argument("--tp", type=int, default=2, help="tensor parallel GPUs for the offline backend")
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--max-images", type=int, default=32)
    p.add_argument("--gpu-mem", type=float, default=0.92)
    p.add_argument(
        "--enforce-eager",
        action="store_true",
        help="no CUDA-graph capture (saves GPU memory, e.g. for TP=1 on one 64 GB GPU)",
    )
    p.add_argument(
        "--tools-python",
        default=os.environ.get("PLAMI_SIM_PYTHON", sys.executable),
        help="python with mcp 1.x for the tool server",
    )
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--max-minutes", type=float, default=120)
    p.add_argument("--max-tokens", type=int, default=8192, help="per answer, thinking included")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Qwen3 thinking mode; --no-thinking turns it off",
    )
    p.add_argument(
        "--keep-images",
        type=int,
        default=16,
        help="images kept in context (0 = all); an observation is 6 images (3 views, RGB + depth)",
    )
    p.add_argument(
        "--prune-batch",
        type=int,
        default=12,
        help="prune old images only once this many extra images exist (prefix-cache friendly); keep + batch < --max-images",
    )
    p.add_argument(
        "--compact-at",
        type=int,
        default=40_000,
        help="compact the history once the prompt exceeds this many tokens (0 = never)",
    )
    p.add_argument("--compact-keep-turns", type=int, default=1, help="model turns kept verbatim after a compaction")
    sys.exit(asyncio.run(run(p.parse_args())))


if __name__ == "__main__":
    main()
