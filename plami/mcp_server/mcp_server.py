"""MCP tool server: serves the tools of one interface folder to the agent."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import logging
import re
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jsonschema
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

try:
    from playwright.async_api import async_playwright
except ImportError:  # pragma: no cover
    async_playwright = None

from mcp_server.kernel import (
    ATTACH_TIMEOUT_S,
    CDP_URL,
    EPISODE_OVER,
    UI_GONE,
    UI_UNATTACHED,
    SimKernel,
    UiKernel,
    attach_ui,
    fetch_sim_json,
)
from mcp_server.utils import interface_dir, interface_manifest, setup_logging

logger = logging.getLogger(__name__)

app = Server("robot")

_ctx: UiKernel | None = None
_tools: dict = {}
_arms: tuple = ()
_env_ready = asyncio.Event()
_ready = asyncio.Event()
_attach_error: str | None = None


def load_interface(spec: str):
    tools_py = interface_dir(spec) / "tools.py"
    if not tools_py.is_file():
        raise ModuleNotFoundError(f"no interface package {spec!r} at {tools_py}")
    mod_spec = importlib.util.spec_from_file_location("plami_interface_tools", tools_py)
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return module.TOOLS


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    await _env_ready.wait()
    return [tool.as_mcp_tool(_arms) for tool in _tools.values()]


@app.call_tool()
async def call_tool(name: str, arguments: dict | None) -> list[types.ContentBlock]:
    await _ready.wait()
    if _ctx is None:
        return [types.TextContent(type="text", text=f"UI not attached: {_attach_error}")]
    t0, before = time.time(), (await fetch_sim_json("env.json")) or {}
    try:
        blocks = await _run(name, arguments, before)
    except Exception as e:
        try:
            await _log_tool(name, arguments, [types.TextContent(type="text", text=str(e))], t0, before, error=True)
        except Exception:
            pass
        raise
    if PRIVILEGED:
        after = (await fetch_sim_json("env.json")) or {}
        if "first_success_step" in after:
            s = after["first_success_step"]
            blocks = list(blocks) + [
                types.TextContent(
                    type="text",
                    text=(
                        f"Success check: the task's conditions have held (first at step {s})."
                        if s is not None
                        else "Success check: the task's conditions have not held yet."
                    ),
                )
            ]
    await _log_tool(name, arguments, blocks, t0, before)
    return _images_as_png(blocks) if IMAGES_AS_PNG else blocks


IMAGES_AS_PNG = os.environ.get("PLAMI_IMAGE_FORMAT", "").lower() == "png"


def _images_as_png(blocks):
    import base64
    import cv2
    import numpy as np

    out = []
    for b in blocks:
        if getattr(b, "type", "") == "image" and getattr(b, "mimeType", "") == "image/jpeg":
            img = cv2.imdecode(np.frombuffer(base64.b64decode(b.data), np.uint8), cv2.IMREAD_UNCHANGED)
            ok, buf = cv2.imencode(".png", img) if img is not None else (False, None)
            if ok:
                b = types.ImageContent(type="image", data=base64.b64encode(buf).decode("ascii"), mimeType="image/png")
        out.append(b)
    return out


def _privileged() -> bool:
    """Whether the toolset passes the simulator's success signal to the agent."""
    p = Path(__file__).resolve().parents[1] / "tools" / "toolsets.py"
    s = importlib.util.spec_from_file_location("plami_toolsets", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return bool(m.TABLE.get(os.environ.get("PLAMI_TOOLSET", m.DEFAULT), {}).get("privileged"))


PRIVILEGED = _privileged()


async def _log_tool(name, arguments, blocks, t0, before, error=False):
    after = (await fetch_sim_json("env.json")) or {}
    shots = before.get("screenshots_dir") or after.get("screenshots_dir")
    if not shots or not os.path.isdir(shots):
        return
    row = {
        "t": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0)),
        "t0": round(t0, 3),
        "tool": name,
        "args": arguments or {},
        "steps_before": before.get("sim_steps_used"),
        "steps_after": after.get("sim_steps_used"),
        "wall_s": round(time.time() - t0, 2),
        "images": sum(getattr(b, "type", "") == "image" for b in blocks),
        "result": "\n".join(b.text for b in blocks if b.type == "text"),
    }
    if error:
        row["error"] = True
    with open(os.path.join(shots, "tool_errors.jsonl" if error else "tools.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


async def _run(name: str, arguments: dict | None, env_before: dict):
    page = getattr(_ctx, "page", None)
    if page is not None and (not page.context.browser.is_connected() or page.is_closed()):
        return [types.TextContent(type="text", text=UI_GONE)]
    if env_before.get("episode_over"):
        return [types.TextContent(type="text", text=EPISODE_OVER)]
    tool = _tools.get(name)
    if tool is None:
        return [types.TextContent(type="text", text=f"Unknown tool: {name}")]
    try:
        jsonschema.validate(arguments or {}, tool.as_mcp_tool(_ctx.arms).inputSchema)
    except jsonschema.ValidationError as e:
        return [types.TextContent(type="text", text=f"Input validation error: {e.message}")]
    return await tool(_ctx, arguments or {})


async def main() -> None:
    global _ctx, _tools
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--interface",
        default=os.environ.get("PLAMI_INTERFACE"),
        required="PLAMI_INTERFACE" not in os.environ,
        help="path of an interface folder (plami/tools/<name>)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="load the interface with the current environment, print the tool names and exit (no server)",
    )
    args = parser.parse_args()
    _tools = load_interface(args.interface)
    if args.check:
        print("tool server check OK:", sorted(_tools), flush=True)
        return
    ui = interface_manifest(args.interface).get("ui", True)
    logger.info(
        f"loaded interface {args.interface!r} ({len(_tools)} tools, {'with' if ui else 'without'} a browser page)"
    )

    async with contextlib.AsyncExitStack() as stack:
        pw = await stack.enter_async_context(async_playwright()) if ui else None
        attach = asyncio.create_task(_attach(pw))
        async with stdio_server() as (read_stream, write_stream):
            await app.run(read_stream, write_stream, app.create_initialization_options())
        attach.cancel()


async def _attach(pw) -> None:
    global _ctx, _arms, _attach_error
    try:
        deadline = time.time() + ATTACH_TIMEOUT_S
        while (info := await fetch_sim_json("env.json")) is None and time.time() < deadline:
            await asyncio.sleep(0.5)
        info = info or {}
        _arms = tuple(info.get("arms") or ())
        if len(_arms) == 1 and "observe" in _tools:
            _tools["observe"].description = _tools["observe"].description.replace(
                "; includes wrist-to-arm mapping for bimanual tasks", ""
            )
        if info.get("base", True) is False:
            for name in ("navigate_to", "move_base"):
                if _tools.pop(name, None) is not None:
                    logger.info(f"no mobile base: tool {name} not registered")
            if "get_proprio" in _tools:
                _tools["get_proprio"].description = re.sub(
                    r" base is the mobile base's position[^.]*\.", "", _tools["get_proprio"].description
                )
        _env_ready.set()
        if pw is None:
            _ctx = SimKernel(arms=_arms)
            _ready.set()
            return
        logger.info(f"Connecting to sim_env_server browser at {CDP_URL} ...")
        page = await attach_ui(pw)
        logger.info(f"Attached to sim_env_server browser (page url={page.url}).")
        _ctx = UiKernel(page, ui_z_offset=float(info["ui_z_offset"]), arms=_arms)
    except Exception as e:
        _attach_error = f"{type(e).__name__}: {e}"
        logger.error(f"[attach] {_attach_error}")
        shots = os.environ.get("PLAMI_SHOTS_DIR")
        if shots and os.path.isdir(shots):
            Path(shots, UI_UNATTACHED).write_text(_attach_error)
        _env_ready.set()
    _ready.set()


def _log_to_shots_dir() -> None:
    shots = os.environ.get("PLAMI_SHOTS_DIR")
    if not shots or not os.path.isdir(shots):
        return
    h = logging.FileHandler(os.path.join(shots, "mcp_server.log"))
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(h)


if __name__ == "__main__":
    setup_logging()
    _log_to_shots_dir()
    try:
        asyncio.run(main())
    except Exception:
        logging.getLogger(__name__).exception("mcp server died")
        raise
