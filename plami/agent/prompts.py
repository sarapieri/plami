"""Composition of the texts the agent reads: guide, task prompt and compaction prompt."""

import json
import os
import re

from plami.tools import toolsets

PKG = os.path.dirname(os.path.dirname(__file__))
TOOLS = os.path.join(PKG, "tools")
GUIDE_PATH = os.path.join(TOOLS, "rgbd", "guide.md")
COMPACTION_PROMPT_PATH = os.path.join(TOOLS, "rgbd", "compaction.txt")
COMPACTION_WF_PATH = os.path.join(TOOLS, "plami", "compaction.txt")
MCP_SERVER_PATH = os.path.join(PKG, "mcp_server", "mcp_server.py")


def build_prompt(language: str) -> str:
    """The task prompt for one task instruction."""
    task_line = f"Task: {language}\n\n" if language else ""
    text = (
        "Control the simulated robot arm to complete the following task.\n\n"
        f"{task_line}"
        "The interface guide in your system prompt describes the tools.\n"
        "Nothing is graded until you say so. When you believe the task is complete, call "
        "end_episode. That call is final: it is the only thing that gets you graded, there "
        "is no second attempt, and you get no feedback before it, so check the scene "
        "yourself first. Fumbling is not failing: you may retry the task as often as you "
        "like within the turn and time budget. What you cannot retry is the declaration.\n"
        "Before each tool call, say in one or two sentences what you are about to do and "
        "why: what you believe the scene looks like, what the last result told you, "
        "what this action is meant to achieve, and whether what it needs is already in place. "
        "Afterward, briefly state all visible changes, expected or not. If something did not "
        "work, say what you think went wrong before trying again.\n"
        "Act fully autonomously; do not ask questions."
    )
    bt = bench_text(os.environ.get("BENCH", "robocasa"))
    grading = bt.get("task_grading_privileged" if family() == "extended" and privileged_flag() else "task_grading")
    if grading and family() == "extended":
        i, j = text.index("Nothing is graded until you say so."), text.index(
            "What you cannot retry is the declaration."
        ) + len("What you cannot retry is the declaration.")
        text = text[:i] + grading.strip() + text[j:]
    return text


PLAMI_GUIDE_PATH = os.path.join(TOOLS, "plami", "guide.md")


BENCH_DIR = os.path.join(TOOLS, "plami", "bench")


def _sections(path: str) -> dict:
    """A guide file as {key: paragraph}: a paragraph starts at '## <key>'."""
    out, key = {}, None
    for line in open(path).read().splitlines():
        if line.startswith("## "):
            key = line[3:].strip()
            out[key] = []
        elif not line.strip():
            continue
        elif key:
            out[key].append(line.strip())
    return {k: " ".join(v) for k, v in out.items()}


def bench_text(bench: str) -> dict:
    """The benchmark's guide sections, tools/plami/bench/<text>.md."""
    from plami.sim import benchmarks

    name = benchmarks.SPECS[bench]["text"] if bench in benchmarks.SPECS else bench
    p = os.path.join(BENCH_DIR, name + ".md")
    return _sections(p) if os.path.exists(p) else {}


_G = _sections(PLAMI_GUIDE_PATH)
TASK_GUIDE = _G["task"]
TOOLS_GUIDE, PLAN_GUIDE, WORKING, IMAGES, COMPLETION_RULE = (
    _G["tools"],
    _G["plan"],
    _G["working"],
    _G["images"],
    _G["completion"],
)
CHECK_ON = "using the execution report and check_policy (if visual verification is needed)"
assert PLAN_GUIDE.count(CHECK_ON) == 1 and all(
    PLAN_GUIDE.count(k) == 1 for k in ("{viewpoint}", "[actions:", "[verify:", "[simulator:", "[manual:", "[nomanual:")
), "guide.md plan paragraph: the check_policy clause and the benchmark/manual places"


def tools_paragraph(
    proprio: bool, stow_tool: bool, reach: bool, policy: bool, manual: bool = True, base: bool = True
) -> str:
    """The tools paragraph of the guide for the active toolset: a tool the toolset lacks loses its clause."""
    p = TOOLS_GUIDE
    reads = (
        ["the gripper pose"]
        + (["the fingers"] if proprio else [])
        + (["the joints"] if proprio else [])
        + (["the base"] if base else [])
    )
    reads = reads[0] if len(reads) == 1 else ", ".join(reads[:-1]) + " and " + reads[-1]
    cuts = [
        (True, "the gripper pose, the fingers, the joints and the base", reads),
        (
            not manual,
            "; move_to moves the gripper to a world-frame pose, set_gripper opens or closes it, navigate_to drives the base, stow_arm parks the arm",
            "; stow_arm parks the arm",
        ),
        (not manual and not stow_tool, "; stow_arm parks the arm", ""),
        (manual and not base, ", navigate_to drives the base", ""),
        (not reach, ", check_reach says whether a pose is within the arm's range", ""),
        (
            not policy,
            "; run_policy hands one atomic action to the learned policy and check_policy shows what it did",
            "",
        ),
    ]
    for on, a, b in cuts:
        if on:
            assert a in p, a
            p = p.replace(a, b, 1)
    return p


def privileged_flag(tools: str | None = None) -> bool:
    """Whether the toolset ends the episode at the first success."""
    return bool(toolsets.flags(tools if tools and tools not in ("rgbd", "extended") else toolset()).get("privileged"))


def plan_paragraph(bt: dict, manual: bool = True, base: bool = True) -> str:
    """The planning paragraph of the guide, filled with the benchmark's text and the toolset's clauses."""
    p = PLAN_GUIDE
    if not manual and bt.get("retry_nomanual"):
        bt = {**bt, "retry": bt["retry_nomanual"]}
    if not base:
        assert "Move the arm or the base only" in p
        p = p.replace("Move the arm or the base only", "Move the arm only", 1)
    if bt.get("retry"):
        i = p.index("Succeeded: proceed by passing the next action to run_policy.")
        assert p.endswith("on this robot.]")
        p = p[:i] + bt["retry"]
    p = p.replace("{viewpoint}", " " + bt["plan_viewpoint"] if bt.get("plan_viewpoint") else "", 1)
    if bt.get("first_call"):
        a = "If the entire task is a single atomic action, pass the instruction to the policy verbatim."
        assert a in p, a
        p = p.replace(a, bt["first_call"], 1)
    p = re.sub(
        r"\[actions:([^\]]*)\]",
        lambda m: m.group(1).replace("{actions}", bt["actions"]) if bt.get("actions") else "",
        p,
    )
    p = re.sub(
        r"\[verify:([^\]]*)\]", lambda m: m.group(1).replace("{verify}", bt["verify"]) if bt.get("verify") else "", p
    )
    p = re.sub(
        r"\[simulator:([^\]]*)\]",
        lambda m: m.group(1).replace("{simulator}", bt["simulator"]) if bt.get("simulator") else "",
        p,
    )
    p = re.sub(r"\[manual:([^\]]*)\]", lambda m: m.group(1) if manual else "", p)
    p = re.sub(r"\[nomanual:([^\]]*)\]", lambda m: "" if manual else m.group(1), p)
    return p


def task_paragraph(bt: dict) -> str:
    """The task paragraph of the guide for an agent without the policy."""
    p = TASK_GUIDE.replace("{viewpoint}", " " + bt["plan_viewpoint"] if bt.get("plan_viewpoint") else "", 1)
    for k in ("actions", "verify", "simulator"):
        p = re.sub(r"\[%s:([^\]]*)\]" % k, lambda m, k=k: m.group(1).replace("{%s}" % k, bt[k]) if bt.get(k) else "", p)
    return p


def working_paragraph(stow_tool: bool, policy: bool, manual: bool = True) -> str:
    """The working paragraph of the guide for the active toolset."""
    p = WORKING
    a = "While in manual control, ensure every coordinate sent to move_to or navigate_to originates directly from a tool (such as a point from query_depth or a pose from get_proprio); never estimate coordinates visually. "
    b = " Stow the arm clear whenever it obstructs required visual feedback."
    assert a in p and b in p
    if not manual:
        p = p.replace(a, "")
    if not policy:
        p = p.replace("While in manual control, ensure every", "Ensure every")
    if not stow_tool:
        p = p.replace(b, "")
    return p


def sections(paras: list, policy: bool, stow_tool: bool, bt: dict, rs: dict | None = None, manual: bool = True) -> list:
    """The guide in sections."""
    by = lambda start: next(p for p in paras if p.startswith(start))
    opening = paras[0].split("\n", 1)[1]
    rule = bt.get("completion", COMPLETION_RULE)
    closing = by("There is no preview")
    i = closing.index(rule)
    robot = [p for p in paras if p.startswith("The base moves") or (rs and p.startswith(rs["text"][:40]))]
    cams = ""
    m = re.search(r" (All cameras ride on the robot: .*?)(?= The arm has seven joints|$)", robot[0])
    if m:
        cams = m.group(1) + " "
        robot[0] = robot[0].replace(m.group(0), "", 1)
    elif rs and rs.get("cameras_sentence") and rs["cameras_sentence"] in robot[0]:
        cams = rs["cameras_sentence"] + " "
        robot[0] = robot[0].replace(" " + rs["cameras_sentence"], "", 1).replace(rs["cameras_sentence"], "", 1)
    plan = next(p for p in paras if "and let the execution complete" in p) if policy else None
    if plan and not stow_tool:
        plan = plan.replace(", including stowing operations", "").replace(
            "; if the report says a joint is at its limit, stow the arm home before the retry, so the policy starts from the configuration it was trained from",
            "",
        )
    images = IMAGES
    if not manual:
        images = images.replace("in the world frame of get_proprio and move_to", "in the world frame of get_proprio", 1)
    out = [
        "# Robot control\n" + opening,
        "## Robot\n" + "\n\n".join(robot),
        "## Images and depth\n" + cams + images,
        "## Tools\n" + by("observe reads") + " " + closing[:i].strip(),
    ]
    work = next(p for p in paras if "Inspect feedback continuously" in p)
    if plan:
        out.append("## Working the task\n" + plan + " " + work)
    else:
        if bt.get("plan_viewpoint") or bt.get("verify"):
            out.append("## The task\n" + task_paragraph(bt))
        out.append("## Control\n" + work)
    out.append("## Finishing\n" + (bt["grading"] + " " if bt.get("grading") else "") + closing[i:])
    return out


def stow() -> bool:
    """Whether stow_arm is in the toolset."""
    return toolsets.flags(toolset())["stow"]


def reach_tool() -> bool:
    """Whether check_reach is in the toolset."""
    return bool(toolsets.flags(toolset()).get("reach"))


def box_form() -> bool:
    """Whether query_depth accepts a box."""
    return bool(toolsets.flags(toolset()).get("box"))


def proprio_flag() -> bool:
    """Proprioception beyond pose and base (finger width, joint angles, joint limits, move outcome)."""
    return bool(toolsets.flags(toolset()).get("proprio"))


def depth_tool() -> bool:
    """Whether query_depth is in the toolset."""
    return bool(toolsets.flags(toolset()).get("depth"))


def robot() -> str | None:
    """Robot spec name used for the guide's robot paragraph."""
    return os.environ.get("PLAMI_ROBOT") or None


def toolset() -> str:
    """The active toolset name."""
    return os.environ.get("PLAMI_TOOLSET", toolsets.DEFAULT)


def manual_flag(tools: str | None = None) -> bool:
    """Whether the direct-control tools (move_to, set_gripper, navigate_to) are in the toolset."""
    tools = tools or toolset()
    return True if tools in ("rgbd", "extended") else bool(toolsets.flags(tools).get("manual", True))


def family(tools: str | None = None) -> str:
    """'rgbd' (basic tools) or 'extended' (world-frame tools) for a toolset name."""
    tools = tools or toolset()
    return tools if tools in ("rgbd", "extended") else toolsets.flags(tools)["family"]


def policy_spec() -> dict | None:
    """The policy behind run_policy, if any."""
    v = os.environ.get("PLAMI_POLICY")
    return json.loads(v) if v else None


def guide(
    policy: dict | None = None,
    tools: str | None = None,
    robot_name: str | None = None,
    stow_tool: bool | None = None,
    bench: str | None = None,
    reach: bool | None = None,
    proprio: bool | None = None,
) -> str:
    """The guide (system-level instructions), composed for the active toolset, benchmark and robot."""
    text = open(GUIDE_PATH).read()
    policy = policy if policy is not None else policy_spec()
    if stow_tool is None:
        stow_tool = toolsets.flags(tools)["stow"] if tools and tools not in ("rgbd", "extended") else stow()
    if reach is None:
        reach = (
            bool(toolsets.flags(tools).get("reach")) if tools and tools not in ("rgbd", "extended") else reach_tool()
        )
    if proprio is None:
        proprio = (
            bool(toolsets.flags(tools).get("proprio"))
            if tools and tools not in ("rgbd", "extended")
            else proprio_flag()
        )
    compact = bool(tools and tools not in ("rgbd", "extended") and toolsets.flags(tools)["interface"] == "plami") or (
        not tools and toolsets.flags(toolset())["interface"] == "plami"
    )
    tools_name = tools
    tools = family(tools)
    manual = manual_flag(tools_name)
    privileged = privileged_flag(tools_name)
    paras = text.split("\n\n")
    if tools == "extended":
        paras = [
            working_paragraph(stow_tool, bool(policy), manual) if p.startswith("get_proprio reports") else p
            for p in paras
            if not p.startswith("observe() defaults") and not p.startswith("move_base drives")
        ]
        paras = [
            (
                p.replace(
                    "End with end_episode when finished.",
                    bench_text(bench if bench is not None else os.environ.get("BENCH", "robocasa")).get(
                        "completion", COMPLETION_RULE
                    )
                    + " End with end_episode when finished.",
                    1,
                )
                if p.startswith("There is no preview")
                else p
            )
            for p in paras
        ]
    robot_name = robot_name or robot()
    rs = None
    if robot_name:
        from plami.sim.robots import spec as robot_spec

        rs = robot_spec(robot_name, joints=proprio)
        paras.insert(1, rs["text"])
        if rs.get("opening"):
            paras[0] = paras[0].replace("the single Panda arm", "the single " + rs["opening"], 1)
        paras = [p for p in paras if not p.startswith("On two-arm tasks")]
        if rs.get("base") is False:
            paras = [
                re.sub(r" It also reports the mobile base: .*? along its yaw(?:, so [^.]*)?\.", "", p)
                .replace(" on its mobile base", "")
                .replace("move_to or navigate_to", "move_to")
                for p in paras
                if not p.startswith("move_base drives")
            ]
    bench = bench if bench is not None else os.environ.get("BENCH", "robocasa")
    bt = bench_text(bench)
    if tools == "extended":
        if policy:
            paras.insert(1, plan_paragraph(bt, manual, rs.get("base", True) if rs else True))
        paras.insert(
            1, tools_paragraph(proprio, stow_tool, reach, bool(policy), manual, rs.get("base", True) if rs else True)
        )
    elif bt.get("viewpoint"):
        paras.insert(2 if robot_name else 1, bt["viewpoint"])
    if compact and not robot_name:
        raise ValueError("the plami interface needs a robot spec (PLAMI_ROBOT)")
    if compact:
        paras[0] = paras[0].replace("the eight registered tools", "the registered tools", 1)
    paras[0] = paras[0].replace("Call observe first.", "Start with an observation.", 1)
    if tools == "extended":
        paras = sections(paras, bool(policy), stow_tool, bt, rs, manual)
    fin = " Each action's conditions are verified when it completes, as described under Working the task, and need no second look. When the last action's effect is verified,"
    if tools == "extended" and not policy:
        paras = [
            p.replace(
                fin,
                " Each action's conditions are verified when it completes and need no second look. When the last action's effect is verified,",
                1,
            )
            for p in paras
        ]
    if tools == "extended" and not manual and bench == "robocasa":
        a = " When the last action's effect is verified, release, withdraw the hand, and take one observation to confirm that nothing was disturbed and the clearances hold."
        assert sum(p.count(a) for p in paras) == 1, a
        paras = [
            p.replace(
                a,
                " When the last action's effect is verified, take one observation to confirm that nothing was disturbed.",
                1,
            )
            for p in paras
        ]
    if privileged:
        a = "Stop on EPISODE OVER; no grading feedback is available."
        assert sum(p.count(a) for p in paras) == 1, a
        paras = [
            p.replace(
                a,
                "Every tool result ends with the benchmark's success check. The episode ends by itself, with EPISODE OVER, as soon as the check holds; until then "
                "the task is not done, so adapt your own checks to it. Call end_episode only if you conclude the task cannot be completed. Stop on EPISODE OVER.",
                1,
            ).replace(" End with end_episode when finished.", "", 1)
            for p in paras
        ]
    paras = _image_size(paras, robot_name)
    return "\n\n".join(paras)


def _image_size(paras, robot_name):
    """Replace the default image size in the guide when the robot has its own."""
    if not robot_name:
        return paras
    from plami.sim.robots import spec as _spec

    v = (_spec(robot_name) or {}).get("image_size") or ""
    if "/" not in v:
        return paras
    obs, raw = v.split("/", 1)
    return [p.replace("224x224", obs).replace("448x448", raw).replace("224px", obs) for p in paras]


def compaction_prompt(tools: str | None = None, robot_name: str | None = None) -> str:
    """The compaction prompt, composed for the active toolset and robot."""
    if family(tools) != "extended":
        return (
            open(COMPACTION_PROMPT_PATH)
            .read()
            .replace("hover/get_pose", "get_proprio")
            .replace("gripper_get_pose", "get_proprio")
            .replace("get a fresh screenshot", "call observe")
            .replace("every screenshot", "every observation")
        )
    robot_name = robot_name or robot()
    spec = None
    if robot_name:
        from plami.sim.robots import spec as robot_spec

        spec = robot_spec(robot_name)
    text = open(COMPACTION_WF_PATH).read()
    text = text.replace("{kind}", spec["kind"] if spec else "robot arm")
    fl = toolsets.flags(tools) if tools and tools not in ("rgbd", "extended") else None
    has_policy = bool(fl.get("policy")) if fl else bool(policy_spec())
    spec_base = bool(spec and spec.get("base"))
    has_manual = manual_flag(tools)
    text = re.sub(r"\[base:([^\]]*)\]", lambda m: m.group(1) if spec_base else "", text)
    text = re.sub(
        r"\[jaw:([^\]]*)\]",
        lambda m: m.group(1) if (bool(fl.get("proprio")) if fl else proprio_flag()) else "",
        text,
        flags=re.S,
    )
    text = re.sub(r"\[manual:([^\]]*)\]", lambda m: m.group(1) if has_manual else "", text, flags=re.S)
    text = re.sub(r"\[nomanual:([^\]]*)\]", lambda m: "" if has_manual else m.group(1), text, flags=re.S)
    text = re.sub(r"\[policy:([^\]]*)\]", lambda m: m.group(1) if has_policy else "", text)
    text = re.sub(r"\[nopolicy:([^\]]*)\]", lambda m: "" if has_policy else m.group(1), text)
    text = re.sub(r"\[stow:([^\]]*)\]", lambda m: m.group(1) if (fl["stow"] if fl else stow()) else "", text)
    text = re.sub(
        r"\[box:([^\]]*)\]", lambda m: m.group(1) if (bool(fl.get("box")) if fl else box_form()) else "", text
    )
    text = re.sub(
        r"\[depth:([^\]]*)\]", lambda m: m.group(1) if (bool(fl.get("depth")) if fl else depth_tool()) else "", text
    )
    text = re.sub(
        r"\[proprio:([^\]]*)\]",
        lambda m: m.group(1) if (bool(fl.get("proprio")) if fl else proprio_flag()) else "",
        text,
    )
    return text
