"""The PLAMI tools: run_policy, check_policy, move_to, navigate_to, query_depth, stow_arm, check_reach, and the tool list composed per toolset."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_TOOLS_DIR = Path(__file__).resolve().parents[1]
rgbd = _load("rgbd_impl", _TOOLS_DIR / "rgbd" / "implementation.py")
motion = rgbd.motion
text, packed, ObservationContext, _wait_ack = rgbd.text, rgbd.packed, rgbd.ObservationContext, rgbd._wait_ack
fetch_sim_json, send_command, EPISODE_OVER = rgbd.fetch_sim_json, rgbd.send_command, rgbd.EPISODE_OVER

_POLICY = json.loads(os.environ["PLAMI_POLICY"]) if os.environ.get("PLAMI_POLICY") else None
try:
    from plami.tools import toolsets as _toolsets
except ImportError:
    _toolsets = _load("toolsets", _TOOLS_DIR / "toolsets.py")
_FLAGS = _toolsets.check_policy(os.environ.get("PLAMI_TOOLSET", _toolsets.DEFAULT), _POLICY is not None)
POLICY_ON, STOW_ON = bool(_FLAGS.get("policy")), bool(_FLAGS.get("stow"))
MANUAL = bool(_FLAGS.get("manual", True))
BASE = bool((_POLICY or {}).get("base", True))
N_JOINTS = int(os.environ.get("PLAMI_JOINTS") or 7)
STROKE_M = float(os.environ.get("PLAMI_STROKE_M") or 0.08)
POSES = (os.environ.get("PLAMI_POSES") or "home clear").split()
VIEWS = (os.environ.get("PLAMI_VIEWS") or "agentview agentview_right wrist").split()
_N_VIEWS = {1: "one", 2: "two", 3: "three", 4: "four"}.get(len(VIEWS), str(len(VIEWS)))
_VIEW_LIST = ", ".join(VIEWS)
_VIEW_AND = (", ".join(VIEWS[:-1]) + " and " + VIEWS[-1]) if len(VIEWS) > 1 else VIEWS[0]
_ALL_VIEWS = "both" if len(VIEWS) == 2 else "all " + _N_VIEWS
rgbd.default_views = lambda d: [v for v in VIEWS if v in d["views"]]
RGBD_IMAGES = "RGB images of the " + ("camera" if len(VIEWS) == 1 else _N_VIEWS + " cameras")
RGBD_VIEWS = "RGB views of the " + ("camera" if len(VIEWS) == 1 else _N_VIEWS + " cameras")


class _ActionTool(motion.Tool):
    async def __call__(self, ctx, arguments):
        async with motion.waypoint_lock:
            stopped = await motion.prepare(ctx, action=True)
            if stopped is not None:
                return stopped
            return await self.run(ctx, arguments)


class RunPolicy(_ActionTool):
    name = "run_policy"

    def __init__(self, spec):
        self.spec = spec
        ex = ", ".join('"' + e + '"' for e in spec["examples"])
        self.description = (
            f"Hand the robot to a learned manipulation policy for one atomic action. Without `steps` it runs until no motion for "
            f"{spec.get('idle_chunks', 2) * spec['chunk']} steps or at most {spec['max_steps']} steps; `steps` caps the run (multiple of {spec['chunk']}, {spec['chunk']} to {spec['max_steps']}, {spec['rate']} steps per second). "
            f"`instruction` is one atomic action of the task, a single skill on a single object, phrased like these: {ex}. A pick and its place are one action: never only the pick or only the place. "
            f"The policy sees the robot's cameras and state and controls the arm and gripper{', and the base' if spec.get('base') else ''}. "
            "It does not know when the action is complete and never reports success. Returns the steps run, what stopped the run, "
            + "what the fingers did during the run (closed on something or on nothing, opened, the object slipped out), "
            + f"the same readout as get_proprio, and {RGBD_VIEWS}. "
            + "If the policy was moving the gripper when the run stopped, the fingers finish before the report. "
            + "Call it again to continue, or with another instruction to switch."
        )
        self.input_schema = {
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "One atomic action, short imperative"},
                "steps": {
                    "type": "integer",
                    "minimum": spec["chunk"],
                    "maximum": spec["max_steps"],
                    "description": f"Optional cap on the simulator steps, multiple of {spec['chunk']}; omit to run until no motion or {spec['max_steps']} steps",
                },
            },
            "required": ["instruction"],
            "additionalProperties": False,
        }

    async def run(self, ctx, args):
        instr = " ".join(str(args.get("instruction", "")).split())
        steps = args.get("steps")
        if not instr:
            raise ValueError("instruction must not be empty")
        octx = ObservationContext(ctx)
        prev = (await motion.robot()).get("update_seq", -1)
        ctx._via_pending = prev
        await send_command({"policy": {"instruction": instr, **({"steps": int(steps)} if steps is not None else {})}})
        stopped = await _wait_ack(ctx, prev, "Policy run", "the call")
        if stopped is not None:
            return stopped
        env = (await fetch_sim_json("env.json")) or {}
        lp = env.get("last_policy") or {}
        if lp.get("error"):
            status = f'Policy "{lp.get("instruction",instr)}": the command failed in the simulator ({lp["error"]}); nothing is known about the motion.'
        elif lp.get("unavailable"):
            status = f'Policy "{lp.get("instruction",instr)}": not available yet, nothing run; try again in a moment.'
        else:
            stop = lp.get("stop")
            w = lp.get("finger_width")
            why = (
                {
                    "idle": f'no motion for {self.spec.get("idle_chunks", 2)*self.spec["chunk"]} steps',
                    "error": "the policy server did not answer; try again",
                    "ended": "the episode ended",
                    "budget": f'{lp.get("requested","?")} steps {"given" if lp.get("steps_given") else "at most"}, {"still moving" if lp.get("moving") else "not moving in the last chunk"}',
                }
            ).get(stop, "no report from the simulator")
            status = (
                f'Policy "{lp.get("instruction",instr)}": {lp.get("steps_run","?")} steps run, {lp.get("total_for_instruction","?")} so far '
                f"for this instruction, stopped: {why}."
            )
            ev = lp.get("events") or []
            if ev:
                said = {
                    "holding": lambda e: f"closed on something at step {e['step']} ({100*e['width']:.1f} cm)",
                    "empty": lambda e: f"closed on nothing at step {e['step']}",
                    "open": lambda e: f"opened at step {e['step']}",
                    "slipped": lambda e: f"the object slipped out at step {e['step']}",
                }
                status += (
                    " Gripper: "
                    + "; ".join(said.get(e["event"], lambda e: f"{e['event']} at step {e['step']}")(e) for e in ev)
                    + "."
                )
            arm = lp.get("arm") or {}
            if arm.get("result") == "contact":
                status += f" Contact {'at the hand' if arm.get('where')=='hand' else 'on the arm'}."
            elif arm.get("result") == "limit":
                status += f" Joints at their limit ({', '.join(arm.get('limits') or [])})."
            if lp.get("settle_steps"):
                status += f' The fingers were still {"opening" if lp.get("gripper_open") else "closing"} when the run stopped and settled over {lp["settle_steps"]} more steps.'
        note = "\n" + EPISODE_OVER if env.get("episode_over") else ""
        readout = motion.proprio_text(await motion.real_pose(ctx))
        return await octx.snap(status + "\n" + readout + note)


class StowArm(_ActionTool):
    name = "stow_arm"
    description = (
        "Move the arm to a named configuration in one call. 'home': the configuration the robot starts in, the arm folded in front, which "
        "partly blocks the base cameras. 'clear': the arm folded back out of both base cameras' view, the wrist camera looking over the "
        "workspace; `look` sets where that camera points after a 'clear' stow: 'mid' (default, 23 degrees below horizontal), 'down' or 'up'; "
        "it has no effect on 'home'. Stowing swings the arm back over the base: let go of any handle or object first; "
        + "with the fingers closed on something it refuses and says so. An empty gripper opens on the way unless the fingers touch something; the base does not move. "
        + f"Returns the configuration reached and the joint offset from it, the same readout as get_proprio, and {RGBD_VIEWS}."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "pose": {
                "type": "string",
                "enum": ["home", "clear"],
                "description": ("home = the start configuration") + "; clear = arm out of the base cameras",
            },
            "look": {
                "type": "string",
                "enum": ["down", "mid", "up"],
                "description": "wrist camera direction, 'clear' only (default mid); ignored for 'home'",
            },
        },
        "required": ["pose"],
        "additionalProperties": False,
    }
    if not BASE:
        description = (
            "Move the arm to a named configuration in one call. 'home': the configuration the robot starts in, the gripper above the table, the one the policy "
            "was trained from. 'clear': the arm raised and turned to the robot's left, out of the agentview camera's view, the wrist camera looking over the whole table. "
            "Stowing moves the arm over the table: let go of any object first; "
            + "with the fingers closed on something it refuses and says so. An empty gripper opens on the way unless the fingers touch something. "
            + f"Returns the configuration reached and the joint offset from it, the same readout as get_proprio, and {RGBD_VIEWS}."
        )
        input_schema = {
            "type": "object",
            "properties": {
                "pose": {
                    "type": "string",
                    "enum": ["home", "clear"],
                    "description": "home = the start configuration; clear = arm out of the agentview camera, wrist camera over the table",
                }
            },
            "required": ["pose"],
            "additionalProperties": False,
        }

    async def run(self, ctx, args):
        pose = str(args.get("pose", ""))
        look = args.get("look")
        if pose not in POSES:
            raise ValueError("pose must be " + " or ".join(f"'{p}'" for p in POSES))
        octx = ObservationContext(ctx)
        side = motion.selected_arm(ctx, args)
        prev = (await motion.robot()).get("update_seq", -1)
        ctx._via_pending = prev
        await send_command(
            {"arm_pose": {"pose": pose, **({"look": str(look)} if look else {}), **({"arm": side} if side else {})}}
        )
        stopped = await _wait_ack(ctx, prev, "Stow")
        if stopped is not None:
            return stopped
        env = (await fetch_sim_json("env.json")) or {}
        st = env.get("last_stow") or {}
        if not st.get("stowed"):
            why = st.get("reason")
            status = (
                (
                    "Not stowed: the fingers are closed on something"
                    + f" (width {100 * (st.get('finger_width') or 0):.1f} cm)"
                    + f"; {'run the policy from here or release first' if POLICY_ON else 'release first or work from where the hand is'}."
                )
                if why == "holding"
                else f"Not stowed: {why or 'no report from the simulator'}."
            )
        else:
            status = (
                f"Stowed: {st['pose']}{' (wrist ' + str(st['look']) + ')' if st.get('look') else ''}{', via home' if st.get('via_home') else ''}, "
                f"{st.get('steps')} steps, joint offset from the configuration {st.get('joint_offset_rad')} rad."
            )
            g = (st.get("gripper") or {}).get("result")
            if g == "opened":
                status += " The gripper opened first."
            elif g == "not opened":
                status += f" The gripper did not open first: the fingers are at {100 * st['gripper']['width']:.1f} of {100 * st['gripper']['stroke']:.1f} cm."
            elif g == "kept closed":
                status += " The gripper stayed closed: the fingers touch something."
            if (st.get("arm") or {}).get("result") in ("contact", "limit"):
                status += " " + move_line({"arm": st["arm"]})
            elif (st.get("arm") or {}).get("result") == "no_progress":
                status += " The arm stopped short of the configuration: no contact, no joint limit."
        note = "\n" + EPISODE_OVER if env.get("episode_over") else ""
        return await octx.snap(status + "\n" + motion.proprio_text(await motion.real_pose(ctx, side)) + note)


class MoveTo(_ActionTool):
    name = "move_to"
    description = (
        "Move the gripper to an absolute target in the world frame that get_proprio reports: x, y, z in metres (fingertip midpoint, "
        "+z up) and roll, pitch, yaw in degrees as get_proprio's rpy_deg. Any argument left out keeps its current value, so one argument "
        "moves along one axis; with none, nothing happens. One waypoint: the controller interpolates and stops short when blocked. Returns "
        + "how the move ended (reached; contact at the hand or on the arm; joints at their limit; no progress), whether a held object slipped out, "
        + f"{RGBD_IMAGES}, the actual pose, the position change and the remaining target error. The fingers keep their state: open or close them "
        "with set_gripper. If the move fell short, look before retrying: the same move again usually stops in the same place"
        + ", and with a joint at its limit it certainly will"
        + ("; stow_arm home unwinds the arm, then approach again." if STOW_ON else ".")
    )
    input_schema = {
        "type": "object",
        "properties": {
            k: {"type": "number", "description": u}
            for k, u in [
                ("x", "World X metres"),
                ("y", "World Y metres"),
                ("z", "World Z metres"),
                ("roll", "degrees, as rpy_deg[0]"),
                ("pitch", "degrees, as rpy_deg[1]"),
                ("yaw", "degrees, as rpy_deg[2]"),
            ]
        },
        "required": [],
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        import math

        given = {k: float(args[k]) for k in self.input_schema["properties"] if args.get(k) is not None}
        if not all(math.isfinite(v) for v in given.values()):
            raise ValueError("Targets must be finite numbers")
        pose = await motion.real_pose(ctx, motion.selected_arm(ctx, args))
        octx = ObservationContext(ctx)
        if pose is None or not given:
            return await octx.snap("move_to did not run: no frame or no target given.\n" + motion.proprio_text(pose))
        pos = np.array([given.get("x", pose["pos"][0]), given.get("y", pose["pos"][1]), given.get("z", pose["pos"][2])])
        cur = np.degrees(pose["euler"])
        rpy = np.array([given.get("roll", cur[0]), given.get("pitch", cur[1]), given.get("yaw", cur[2])])
        blocks = await motion.execute(octx, pose, pos, np.radians(rpy), pose["open"], "Executed move_to.")
        after = await motion.real_pose(ctx, pose["side"])
        if after is not None and blocks and blocks[0].type == "text" and EPISODE_OVER not in blocks[0].text:
            blocks[0] = text(
                blocks[0].text
                + "\nRemaining target error (m): "
                + json.dumps([round(float(v), 4) for v in pos - after["pos"]])
            )
        return blocks


class NavigateTo(_ActionTool):
    name = "navigate_to"
    description = (
        "Drive the mobile base to an absolute goal in the world frame that get_proprio reports: x, y in metres and yaw in degrees "
        "(the base's forward axis points along its yaw); an omitted yaw keeps the current heading, with no arguments nothing happens. "
        "The arm keeps its pose relative to the base. Returns "
        + "whether the goal was reached or the drive was blocked, "
        + f"{RGBD_IMAGES}, the remaining goal error and "
        "the gripper and base poses. All cameras ride on the robot, so every drive changes the views. Use it to reach objects and fixtures "
        "beyond the arm's reach, then work with the arm; choose a goal close to and squarely facing the target, with the arm free."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "World X metres"},
            "y": {"type": "number", "description": "World Y metres"},
            "yaw": {"type": "number", "description": "Heading, degrees, as base.yaw_deg"},
        },
        "required": [],
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        import math

        given = {k: float(args[k]) for k in ("x", "y", "yaw") if args.get(k) is not None}
        if not all(math.isfinite(v) for v in given.values()):
            raise ValueError("Goal must be finite numbers")
        octx = ObservationContext(ctx)
        before = await motion.robot()
        b0 = before.get("base") or {}
        if not given or not b0:
            return await octx.snap("navigate_to did not run: no goal given or no base pose.")
        goal = {
            "x": given.get("x", b0["position"][0]),
            "y": given.get("y", b0["position"][1]),
            "yaw": math.radians(given["yaw"]) if "yaw" in given else None,
        }
        prev = before.get("update_seq", -1)
        ctx._via_pending = prev
        await send_command({"base_goto": goal})
        stopped = await _wait_ack(ctx, prev, "Base goal")
        if stopped is not None:
            return stopped
        env = (await fetch_sim_json("env.json")) or {}
        after = await motion.robot()
        b1 = after.get("base") or {}
        if not b1.get("position") or b1.get("yaw") is None:
            return await octx.snap(
                "navigate_to ran, but the base pose could not be read afterwards; call get_proprio."
                + ("\n" + EPISODE_OVER if env.get("episode_over") else "")
            )
        gyaw = goal["yaw"] if goal["yaw"] is not None else b0["yaw"]
        dyaw = (gyaw - b1["yaw"] + math.pi) % (2 * math.pi) - math.pi
        err = {
            "d_pos_m": [round(goal["x"] - b1["position"][0], 4), round(goal["y"] - b1["position"][1], 4)],
            "d_yaw_deg": round(math.degrees(dyaw), 2),
        }
        note = "\n" + EPISODE_OVER if env.get("episode_over") else ""
        line = motion.result_line(env)
        return await octx.snap(
            "Executed navigate_to."
            + (" " + line if line else "")
            + "\nRemaining goal error: "
            + json.dumps(err)
            + "\n"
            + motion.proprio_text(await motion.real_pose(ctx))
            + note
        )


_BOX_TIMEOUT_S = float(os.environ.get("PLAMI_BOX_TIMEOUT_S") or 0)
_NO_ANSWER = (
    f"query_depth got no answer from the simulator in time; call it again."
    if _BOX_TIMEOUT_S
    else f"query_depth unavailable: no frame from the simulator yet; call observe first."
)


class QueryDepth(motion.Tool):
    name = "query_depth"
    description = (
        "Read the 3D point at pixel (u right, v down, top-left pixel centre (0,0)) of the 224x224 image of a view, in the fixed "
        "world frame shared by move_to, navigate_to and get_proprio: pixel and native depth give the point in the camera, the "
        "camera's calibration places it in the world. frame_id names the snapshot the image belongs to (the frame_id written "
        "with the images; the last 8 snapshots are kept, default = the current one), so a point read off an earlier image is "
        "still a correct world location unless the scene changed. Pixels from a native camera_raw image must be halved. Median "
        "over a 5x5 window. Returns the point, its depth in metres and whether it is valid (black in the depth image = invalid). "
        "No movement, no image."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "view": {"type": "string", "enum": VIEWS, "description": "camera name"},
            "u": {"type": "number", "minimum": 0, "maximum": 223},
            "v": {"type": "number", "minimum": 0, "maximum": 223},
            "frame_id": {
                "type": "integer",
                "description": "frame_id of the image being read; omitted = the current snapshot",
            },
        },
        "required": ["view", "u", "v"],
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        q = f"point.json?view={args['view']}&u={float(args['u'])}&v={float(args['v'])}"
        if args.get("frame_id") is not None:
            q += f"&frame_id={int(args['frame_id'])}"
        d = await fetch_sim_json(q)
        if not d:
            raise RuntimeError(_NO_ANSWER)
        if "error" in d:
            raise ValueError(d["error"])
        return [text(packed(d))]


class QueryDepthBox(QueryDepth):
    description = (
        "Read 3D geometry from a view's depth map, in the world frame used by move_to, navigate_to and get_proprio. Coordinates are "
        "in the 224x224 image (u right, v down); pixels read off a camera_raw image (448x448) must be halved. Pixel form (u, v): the 3D "
        "point there and its depth, median over 5x5, invalid where the depth image is black. Box form [u0, v0, u1, v1], cells 8 or 16: a "
        "depth grid and a height grid over the box, plus a summary of the nearest layer (split from what is behind at the nearest depth gap "
        "of 3 cm or more): its share of the points, depth, 3D centre, its centre relative to the fingertips (ahead or behind, left or right, "
        "above or below as in the wrist image), world extent and best-fit plane with its residual, and what lies behind. The box form gives "
        "a surface's orientation, an object's size or edges, or several points at once; the pixel form, one exact point. It reads the "
        "native depth, not the 8-bit image, so it resolves millimetres. A small depth gap at the split means the nearest-layer summary is "
        'uncertain. A plane residual of centimetres, flagged "not one surface", means the box covers more than one surface or a protruding '
        "part such as a handle: draw a tighter box, or follow up with the pixel form. Before closing the fingers, read the placement relative "
        "to the fingertips from the summary rather than combining points and poses by hand. frame_id selects the snapshot, one of the last 8 "
        "(default the current one): pass the frame_id written with the image being read; the point comes from that snapshot's depth and "
        "camera pose, so it stays valid after the robot has moved, as long as the scene has not changed. Typical use: a box to read a "
        "surface, an edge or an object's size and facing in one call, then the pixel that becomes the move_to target, checking that the "
        "returned depth matches what the image suggests. No movement, no image."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "view": {"type": "string", "enum": VIEWS, "description": "camera name"},
            "u": {"type": "number", "minimum": 0, "maximum": 223},
            "v": {"type": "number", "minimum": 0, "maximum": 223},
            "box": {
                "type": "array",
                "items": {"type": "number", "minimum": 0, "maximum": 223},
                "minItems": 4,
                "maxItems": 4,
                "description": "[u0, v0, u1, v1] in the 224x224 image; box form instead of u, v",
            },
            "cells": {
                "type": "integer",
                "enum": [8, 16],
                "description": "grid size of the box form (default 8; 16 = depth grid only, finer)",
            },
            "frame_id": {
                "type": "integer",
                "description": "frame_id of the image being read; omitted = the current snapshot",
            },
        },
        "required": ["view"],
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        if args.get("box") is None:
            if args.get("u") is None or args.get("v") is None:
                raise ValueError("query_depth needs u and v (pixel form) or box=[u0, v0, u1, v1] (box form)")
            return await super().run(ctx, args)
        q = f"region.json?view={args['view']}&box={','.join(str(float(x)) for x in args['box'])}&cells={int(args.get('cells') or 8)}"
        if args.get("frame_id") is not None:
            q += f"&frame_id={int(args['frame_id'])}"
        d = await fetch_sim_json(q, timeout=_BOX_TIMEOUT_S or 1.0)
        if not d:
            raise RuntimeError(_NO_ANSWER)
        if "error" in d:
            raise ValueError(d["error"])
        return [text(format_region(d))]


class CheckReach(motion.Tool):
    name = "check_reach"
    description = (
        "Say whether the arm can hold a fingertip pose, given in the frame and units of move_to, from the current base pose or from a "
        "given one (base_x, base_y, base_yaw), to check a target before reaching or a drive goal before driving. Joint ranges only, with "
        "the usual margin from their stops: it knows nothing about obstacles, so a reachable pose can still be blocked by the scene. If the "
        "pose is out of range it says why (too close: the elbow would fold past its limit; too far) and the smallest base shift along the "
        "heading, up to 30 cm back or 20 cm forward, that brings it in range, with that base position. No movement, no image."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "x": {"type": "number", "description": "World X metres"},
            "y": {"type": "number", "description": "World Y metres"},
            "z": {"type": "number", "description": "World Z metres"},
            "roll": {"type": "number", "description": "degrees, as rpy_deg[0]; omitted = the current hand orientation"},
            "pitch": {"type": "number", "description": "degrees, as rpy_deg[1]"},
            "yaw": {"type": "number", "description": "degrees, as rpy_deg[2]"},
            "base_x": {"type": "number", "description": "metres; omitted = the current base pose"},
            "base_y": {"type": "number", "description": "metres"},
            "base_yaw": {"type": "number", "description": "degrees"},
        },
        "required": ["x", "y", "z"],
        "additionalProperties": False,
    }
    if not BASE:
        description = (
            "Say whether the arm can hold a hand pose, given in the frame and units of move_to, to check a target before reaching. Joint ranges only, with "
            "the usual margin from their stops: it knows nothing about obstacles, so a reachable pose can still be blocked by the scene. If the pose is out of "
            "range it says why (too close: the elbow would fold past its limit; too far; joints at their limit). No movement, no image."
        )
        input_schema = {
            "type": "object",
            "properties": {k: v for k, v in input_schema["properties"].items() if not k.startswith("base_")},
            "required": ["x", "y", "z"],
            "additionalProperties": False,
        }

    async def run(self, ctx, args):
        side = motion.selected_arm(ctx, args)
        q = (
            "reach.json?"
            + "&".join(
                f"{k}={float(args[k])}"
                for k in ("x", "y", "z", "roll", "pitch", "yaw", "base_x", "base_y", "base_yaw")
                if args.get(k) is not None
            )
            + (f"&arm={side}" if side else "")
        )
        import httpx, mcp_server.kernel as kernel

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.get(f"{kernel.SIM_HTTP_BASE}/{q}")
                r.raise_for_status()
                d = r.json()
        except Exception as e:
            raise RuntimeError(
                f"check_reach got no answer from the simulator ({type(e).__name__}); try again, or observe first if nothing has run yet."
            )
        if "error" in d:
            raise ValueError(d["error"])
        return [text(format_reach(d))]


class CheckPolicy(motion.Tool):
    name = "check_policy"
    description = (
        "Show what the last run_policy call did, as the policy saw it: "
        + "one image whose columns are moments of the call in time order "
        "(its first and last steps, the steps of any gripper events during the call, the others evenly spaced in between), each labelled "
        "with its step and event, and "
        + (
            "its row is the " + VIEWS[0] + " camera"
            if len(VIEWS) == 1
            else "whose rows are the " + _VIEW_AND + " cameras"
        )
        + ". `columns` (6 to 12, default 8) sets "
        "how many moments are shown: more for a short or subtle action such as a press. No movement. The last column is the scene at the end of the call."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "columns": {
                "type": "integer",
                "minimum": 6,
                "maximum": 12,
                "description": "moments shown, 6 to 12 (default 8)",
            }
        },
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        import httpx, mcp_server.kernel as kernel

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(
                    f"{kernel.SIM_HTTP_BASE}/policy_grid.json", params={"columns": int(args.get("columns") or 8)}
                )
                r.raise_for_status()
                d = r.json()
        except Exception as e:
            raise RuntimeError(f"check_policy got no answer from the simulator ({type(e).__name__}); try again.")
        if "error" in d:
            raise ValueError(d["error"])
        return [rgbd.types.ImageContent(type="image", data=d["image"], mimeType="image/jpeg")]


def format_reach(d):
    """check_reach as the model reads it."""
    b = d["base"]
    where = f"base ({b[0]:.2f}, {b[1]:.2f}, yaw {b[2]:.0f} deg)" if d.get("given_base") else "the current base pose"
    why = {
        "too close": "the elbow would have to fold past its limit (too close to the base)",
        "too far": "the elbow would have to straighten past its limit (too far)",
    }.get(d.get("why"))
    scope = "arm range only: obstacles are not checked"
    if b is None:
        if d["reachable"]:
            return f"Reachable ({scope})."
        if not why:
            why = (
                ("joints at their limit: " + ", ".join(d["limits"]))
                if d.get("limits")
                else "no arm configuration within the joint ranges reaches it"
            )
        return f"Not reachable: {why} (arm range only: obstacles are not checked)."
    if d["reachable"]:
        return f"Reachable from {where} (arm range only: obstacles are not checked)."
    if not why:
        why = (
            ("joints at their limit: " + ", ".join(d["limits"]))
            if d.get("limits")
            else "no arm configuration within the joint ranges reaches it"
        )
    out = f"Not reachable from {where}: {why}."
    sh = d.get("shift")
    if sh:
        out += f" Reachable with the base {abs(sh['m'])*100:.0f} cm further {'back' if sh['m']<0 else 'forward'}, at ({sh['base'][0]:.2f}, {sh['base'][1]:.2f}), same heading."
    else:
        rng = {"too close": "30 cm back", "too far": "20 cm forward"}.get(d.get("why"), "30 cm back or 20 cm forward")
        out += f" No base shift up to {rng} along the heading makes it reachable with this hand orientation."
    return out + " Arm range only: obstacles are not checked."


def format_region(d):
    """The box form as the model reads it."""
    dec = 3 if d["cells"] > 8 else 2

    def num(x):
        if x is None:
            return "-"
        return f"{round(x/0.005)*0.005:.3f}" if dec == 3 else f"{x:.2f}"

    head = (
        f"query_depth box {[round(x,1) for x in d['box']]} view {d['view']} frame {d['frame_id']}: cells {d['cells']} "
        f"({d['cell_px'][0]}x{d['cell_px'][1]} px each), valid {round(100*d['valid_fraction'])}%"
    )
    if not d.get("valid"):
        return head + f"\ninvalid: {d.get('reason','')}"
    f = d["front"]
    ex = f["extent"]
    layer = (
        f"split at {f['split_m']:.2f} m (gap {round(100*f['gap_m'])} cm)"
        if f["split_m"] is not None
        else "one layer, no gap over 3 cm"
    )
    lines = [
        head,
        f"front layer: {round(100*f['share'])}% of points, depth {f['depth_m']:.2f} m ({f['depth_range_m'][0]:.2f}..{f['depth_range_m'][1]:.2f}), {layer}, "
        f"centre ({f['centre'][0]:.3f}, {f['centre'][1]:.3f}, {f['centre'][2]:.3f}), extent x {ex[0][0]:.2f}..{ex[0][1]:.2f}  y {ex[1][0]:.2f}..{ex[1][1]:.2f}  z {ex[2][0]:.2f}..{ex[2][1]:.2f}",
    ]
    j = d.get("jaw") or {}
    if j and "error" not in j:
        cm = lambda x: f"{abs(round(100*x))} cm"
        ahead = f"{cm(j['ahead_m'])} {'ahead of' if j['ahead_m']>=0 else 'behind'} the fingertips"
        if j.get("image"):
            im = j["image"]
            lines.append(
                f"relative to the jaw: {ahead}, {cm(im['right_m'])} to the {'right' if im['right_m']>=0 else 'left'} of the jaw centre, "
                f"{cm(im['up_m'])} {'above' if im['up_m']>=0 else 'below'} it (left/right and above/below as in the wrist image)"
            )
        else:
            lines.append(
                f"relative to the jaw: {ahead}, {cm(j['opening_m'])} along the fingers' opening line, {cm(j['across_m'])} across it"
            )
    p = d.get("plane")
    if p:
        n = p["normal"]
        lines.append(
            f"plane: normal ({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f}), tilt {round(p['tilt_deg'])} deg from horizontal, residual {round(p['residual_mm'])} mm"
            + ("" if p["one_surface"] else " (not one surface)")
        )
    else:
        lines.append("plane: too few points")
    if d.get("behind"):
        lines.append(f"behind: {round(100*d['behind']['share'])}% of points, median {d['behind']['depth_m']:.2f} m")
    if d.get("warning"):
        w = d["warning"]
        lines.append(
            f"note: another gap of {round(100*w['gaps_m'][1])} cm at {w['layers_m'][1]:.2f} m behind the front layer (more layers back there)"
        )

    def grid(name, G, unit_dec):
        cw = 7
        out = [f"{name:<11} u=" + "".join(f"{u:>{cw}.1f}" for u in d["u_centres"])]
        for v, row in zip(d["v_centres"], G):
            out.append(
                f"   v={v:<7.1f} "
                + "".join(f'{(num(x) if unit_dec==dec else ("-" if x is None else f"{x:.2f}")):>{cw}}' for x in row)
            )
        return out

    lines.append("")
    lines += grid("depth (m)", d["depth_grid"], dec)
    if d.get("height_grid"):
        lines.append("")
        lines += grid("height (m)", d["height_grid"], 2)
    return "\n".join(lines)


def proprio_extra(pose, joints=False):
    """Extra fields of a pose readout: finger width, joint angles, joints at a range end."""
    return {
        **({"finger_width_m": round(float(pose["finger_width"]), 4)} if pose.get("finger_width") is not None else {}),
        **({"joints_deg": pose["joints_deg"]} if joints and pose.get("joints_deg") is not None else {}),
        **({"joints_at_limit": pose["joints_at_limit"]} if pose.get("joints_at_limit") else {}),
    }


def move_line(lm):
    """The movement result the env server classified (env.json last_move) as one sentence per part."""
    lm = lm or {}
    parts = []
    if lm.get("error"):
        return f"The command failed in the simulator ({lm['error']}); nothing is known about the motion: the pose and views below are the current state."
    a = lm.get("arm") or {}
    r = a.get("result")
    if r == "reached" and lm.get("gripper") and lm["gripper"].get("result") != "slipped":
        pass
    elif r == "reached":
        parts.append("Move ended: reached.")
    elif r == "contact":
        parts.append(
            f"Move ended: contact {'at the hand' if a.get('where') == 'hand' else 'on the arm'}, it could not push further."
            + (f" Joints at their limit: {', '.join(a['limits'])}." if a.get("limits") else "")
        )
    elif r == "limit":
        parts.append(f"Move ended: no progress, joints at their limit ({', '.join(a.get('limits') or [])}).")
    elif r == "no_progress":
        parts.append("Move ended: no progress, no contact, no joint limit.")
    g = lm.get("gripper") or {}
    if g.get("result") == "holding":
        parts.append(f"Gripper closed: holding something, {100 * g['width']:.1f} cm.")
    elif g.get("result") == "empty":
        parts.append("Gripper closed: closed on nothing.")
    elif g.get("result") == "open":
        parts.append("Gripper opened.")
    elif g.get("result") == "not_open":
        parts.append(f"The fingers did not open: they are at {100 * g['width']:.1f} of {100 * g['stroke']:.1f} cm.")
    elif g.get("result") == "slipped":
        parts.append("The object slipped out: the fingers are closed on nothing.")
    b = lm.get("base") or {}
    if b.get("result") == "reached":
        parts.append("Drive ended: reached.")
    elif b.get("result") == "blocked":
        parts.append(
            f"Drive ended: blocked, {100 * b.get('short_m', 0):.0f} cm short of the goal."
            if b.get("short_m", 0) >= 0.05
            else f"Drive ended: blocked, {abs(b.get('yaw_off_deg', 0)):.0f} degrees short of the heading."
        )
    return " ".join(parts)


_N_JOINTS_WORD = {6: "six", 7: "seven"}.get(N_JOINTS, str(N_JOINTS))


class GetProprioFull(motion.GetProprio):
    description = (
        "Read the robot's current state. position is the fingertip midpoint in world-frame metres, the frame the move tools use; approach and "
        "opening are unit vectors along the hand's approach direction and the line the fingers close along; rpy_deg is the hand orientation as "
        "roll, pitch, yaw in degrees, the form move_to takes; a top-down grasp is roll +/-180, pitch 0, yaw 0. gripper is the last open/closed "
        f"command (it stays closed while holding an object); finger_width_m is the measured distance between the fingers, 0 to {STROKE_M:g} m. joints_deg "
        f"is the {_N_JOINTS_WORD} arm joint angles in degrees from the shoulder to the wrist; joints_at_limit, present only when a joint is at the end of its "
        "range, names those joints. "
        + ("base is the mobile base's position (x, y) and yaw in degrees in the same world frame. " if BASE else "")
        + "No action or image."
    )

    async def run(self, ctx, arguments):
        return [
            text(motion.proprio_text(await motion.real_pose(ctx, motion.selected_arm(ctx, arguments)), joints=True))
        ]


class SetGripperFull(rgbd.SetGripper):
    _a = "Returns selected calibrated RGB-D images and real pose. "
    assert _a in rgbd.SetGripper.description
    description = rgbd.SetGripper.description.replace(
        _a,
        "Returns selected calibrated RGB-D images and the real pose, and says whether the fingers "
        "closed on something (holding, with the width) or on nothing, or opened. ",
    )


def _header_meta(d, depth):
    return {"frame_id": d["frame_id"]}


def _view_meta(v, depth):
    if not depth:
        return {}
    return {"T_robot_from_camera": [[round(x, 4) for x in row] for row in v["T_robot_from_camera"][:3]]}


rgbd.header_meta, rgbd.view_meta = _header_meta, _view_meta

motion.proprio_extra = proprio_extra
motion.result_line = lambda env: move_line((env or {}).get("last_move"))
if not MANUAL:
    for _a in (", the frame the move tools use", ", the form move_to takes"):
        assert _a in GetProprioFull.description, _a
        GetProprioFull.description = GetProprioFull.description.replace(_a, "", 1)
    for _cls in (QueryDepth, QueryDepthBox):
        _cls.description = _cls.description.replace(
            "Before closing the fingers, read the placement relative to the fingertips from the summary rather than combining points and poses by hand. ",
            "",
        )
if _FLAGS.get("privileged"):
    rgbd.EndEpisode.description = "Declare that the task cannot be completed and end the episode; the episode ends by itself when the task succeeds. Returns confirmation only."
_PROPRIO_TOOL = GetProprioFull()
_GRIPPER_TOOL = SetGripperFull()
rgbd.action_depth_images = False
_GRIPPER_TOOL.description = _GRIPPER_TOOL.description.replace("selected calibrated RGB-D images", RGBD_IMAGES)
_OBSERVE = rgbd.Observe()
_OBSERVE.description = (
    "Read the cameras: for each, a 224x224 RGB image and its aligned grayscale depth PNG, with the camera's calibration "
    "(T_robot_from_camera rows)"
    + ", which query_depth uses"
    + ". Views: "
    + (_VIEW_LIST + "; default " + _ALL_VIEWS if len(VIEWS) > 1 else VIEWS[0] + " (the only camera)")
    + ". Every action returns the "
    + RGBD_IMAGES
    + "; depth images come only from observe"
    + ". No movement."
)
_OBSERVE.input_schema = {
    "type": "object",
    "properties": {
        "views": {
            "type": "array",
            "items": {"type": "string", "enum": VIEWS},
            "minItems": 1,
            "maxItems": len(VIEWS),
            "uniqueItems": True,
            "description": "camera names, a subset of " + _VIEW_LIST + " (default " + _ALL_VIEWS + ")",
        }
    },
    "additionalProperties": False,
}


async def _observe_run(self, ctx, args):
    d = await rgbd.snapshot()
    views = rgbd.selected(d, args.get("views", rgbd.default_views(d)))
    return await rgbd.arm_metadata(ctx) + rgbd.image_blocks(d, views)


_OBSERVE.run = _observe_run.__get__(_OBSERVE)

_MOTION = (
    *([MoveTo(), *([NavigateTo()] if BASE else [])] if MANUAL else []),
    QueryDepthBox(),
    *([_GRIPPER_TOOL] if MANUAL else []),
    *([StowArm()] if _FLAGS["stow"] else []),
    *([CheckReach()] if _FLAGS.get("reach") else []),
)
if MANUAL and not BASE:
    for _cls, _pairs in (
        (
            QueryDepth,
            (
                (
                    "world frame shared by move_to, navigate_to and get_proprio",
                    "world frame shared by move_to and get_proprio",
                ),
            ),
        ),
        (
            QueryDepthBox,
            (
                (
                    "in the world frame used by move_to, navigate_to and get_proprio",
                    "in the world frame used by move_to and get_proprio",
                ),
            ),
        ),
    ):
        _d = _cls.description
        for _a, _b in _pairs:
            assert _a in _d, _a
            _d = _d.replace(_a, _b, 1)
        _cls.description = _d
if not MANUAL:
    for _cls, _pairs in (
        (QueryDepth, (("world frame shared by move_to, navigate_to and get_proprio", "world frame of get_proprio"),)),
        (
            QueryDepthBox,
            (
                (
                    "in the world frame used by move_to, navigate_to and get_proprio",
                    "in the world frame of get_proprio",
                ),
                (
                    "then the pixel that becomes the move_to target, checking",
                    "then the pixel form for an exact point, checking",
                ),
            ),
        ),
    ):
        _d = _cls.description
        for _a, _b in _pairs:
            assert _a in _d, _a
            _d = _d.replace(_a, _b, 1)
        _cls.description = _d
_RAW, _VIEWS = rgbd.CameraRaw(), rgbd.CameraViews()
_RAW.description = "Read one camera at its native resolution, 448x448 RGB, for detail; no depth."
_RAW.input_schema = {
    "type": "object",
    "properties": {"view": {"type": "string", "enum": VIEWS, "description": "camera name"}},
    "required": ["view"],
    "additionalProperties": False,
}
_VIEWS.description = (
    "Read the " + _N_VIEWS + " cameras" if len(VIEWS) > 1 else "Read the camera"
) + " at 224x224 RGB, labelled; no depth."
TOOLS = {
    t.name: t
    for t in (
        _OBSERVE,
        _RAW,
        _VIEWS,
        _PROPRIO_TOOL,
        *_MOTION,
        *([RunPolicy(_POLICY)] if _POLICY else []),
        *([CheckPolicy()] if _POLICY and _FLAGS.get("check") else []),
        rgbd.EndEpisode(),
    )
}


def _image_size_texts():
    v = os.environ.get("PLAMI_IMAGE_SIZE", "")
    if "/" not in v:
        return
    obs, raw = v.split("/", 1)
    rep = lambda t: t.replace("224x224", obs).replace("448x448", raw).replace("224px", obs)
    W, H = (int(x) for x in obs.lower().split("x"))
    for t in TOOLS.values():
        t.description = rep(t.description)
        t.input_schema = json.loads(rep(json.dumps(t.input_schema)))
        props = t.input_schema.get("properties", {})
        if "u" in props:
            props["u"]["maximum"] = W - 1
        if "v" in props:
            props["v"]["maximum"] = H - 1
        if "box" in props:
            props["box"]["items"]["maximum"] = max(W, H) - 1


_image_size_texts()
