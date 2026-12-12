"""RGB-D waypoint tools over motion.py's immediate waypoint semantics."""

import importlib.util
import json
from pathlib import Path


import mcp.types as types
from mcp_server.kernel import fetch_sim_json, send_command, EPISODE_OVER

_spec = importlib.util.spec_from_file_location("rgbd_motion", Path(__file__).with_name("motion.py"))
motion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(motion)


def text(s):
    return types.TextContent(type="text", text=s)


def packed(d):
    return json.dumps(d, separators=(",", ":"))


async def snapshot():
    d = await fetch_sim_json("rgbd.json")
    if not d or not d.get("views"):
        raise RuntimeError("RGB-D snapshot unavailable. This interface requires the opt-in RGB-D sensor backend.")
    return d


def selected(d, views):
    unknown = [v for v in views if v not in d["views"]]
    if unknown:
        raise ValueError(f'Unknown cameras {unknown}; available: {list(d["views"])}')
    return views


def default_views(d):
    return (
        ["agentview"]
        + [n for n in d["views"] if n == "agentview_right"]
        + [n for n in d["views"] if n == "wrist" or n.startswith("wrist_")]
    )


async def arm_metadata(ctx):
    if len(getattr(ctx, "arms", ())) > 1:
        r = await motion.robot()
        return [
            text(
                packed(
                    {
                        "arms": {v["side"]: a for a, v in r.get("arms", {}).items()},
                        "wrist_cameras": r.get("wrist_cameras", {}),
                    }
                )
            )
        ]
    return []


def header_meta(d, depth):
    return {
        "frame_id": d["frame_id"],
        **(
            {"camera_frame": d["camera_frame"], "robot_frame": d["robot_frame"], "depth_encoding": d["depth_encoding"]}
            if depth
            else {}
        ),
    }


def view_meta(v, depth):
    return {"K": v["K"], "T_robot_from_camera": v["T_robot_from_camera"]} if depth else {}


action_depth_images = True


def image_blocks(d, views, *, depth=True, raw=False, depth_images=True):
    blocks = [text(packed(header_meta(d, depth)))]
    for name in views:
        v = d["views"][name]
        meta = {"view": name, "resolution": v["native_resolution"] if raw else v["resolution"]}
        meta.update(view_meta(v, depth))
        blocks.append(text(packed(meta)))
        blocks.extend(
            [
                text(f"view: {name}_rgb"),
                types.ImageContent(type="image", data=v["raw"] if raw else v["rgb"], mimeType="image/jpeg"),
            ]
        )
        if depth and depth_images:
            blocks.extend(
                [text(f"view: {name}_depth"), types.ImageContent(type="image", data=v["depth"], mimeType="image/png")]
            )
    return blocks


class ObservationContext:
    def __init__(self, ctx):
        object.__setattr__(self, "inner", ctx)

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def __setattr__(self, k, v):
        setattr(self.inner, k, v)

    async def snap(self, note=None):
        d = await snapshot()
        views = selected(d, getattr(self.inner, "_rgbd_views", default_views(d)))
        return (
            ([text(note)] if note else [])
            + await arm_metadata(self.inner)
            + image_blocks(d, views, depth_images=action_depth_images)
        )


class Observe(motion.Tool):
    name = "observe"
    description = "Read synchronized calibrated RGB-D for selected cameras at 224x224; remembers this ordered selection for action feedback. No movement. Defaults agentview, agentview_right and all wrist cameras; includes wrist-to-arm mapping for bimanual tasks."
    input_schema = {
        "type": "object",
        "properties": {
            "views": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 9, "uniqueItems": True}
        },
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        d = await snapshot()
        views = selected(d, args.get("views", default_views(d)))
        ctx._rgbd_views = list(views)
        return await arm_metadata(ctx) + image_blocks(d, views)


class CameraRaw(motion.Tool):
    name = "camera_raw"
    description = "Read one native RGB camera image, normally 448x448, no resize, no depth. Does not change selected observation cameras."
    input_schema = {
        "type": "object",
        "properties": {"view": {"type": "string"}},
        "required": ["view"],
        "additionalProperties": False,
    }

    async def run(self, ctx, args):
        d = await snapshot()
        return image_blocks(d, selected(d, [args["view"]]), depth=False, raw=True)


class CameraViews(motion.Tool):
    name = "camera_views"
    description = "Survey all available cameras as individually labeled 224x224 RGB images in stable order. No depth; does not change action-feedback selection."

    async def run(self, ctx, args):
        d = await snapshot()
        return (
            await arm_metadata(ctx)
            + [text(packed({"available_views": list(d["views"])}))]
            + image_blocks(d, list(d["views"]), depth=False)
        )


class SetPose(motion.SetPose):
    description = motion.SetPose.description.replace("screenshot", "selected calibrated RGB-D images")

    async def run(self, ctx, args):
        return await super().run(ObservationContext(ctx), args)


class SetGripper(motion.SetGripper):
    description = motion.SetGripper.description.replace("screenshot", "selected calibrated RGB-D images")

    async def run(self, ctx, args):
        return await super().run(ObservationContext(ctx), args)


class EndEpisode(motion.Tool):
    name = "end_episode"
    description = "Declare completion and end the episode. Returns confirmation only; no grading or success signal."

    async def run(self, ctx, args):
        await send_command({"done": True, "done_by": "agent"})
        return [text(EPISODE_OVER)]


class MoveBase(motion.Tool):
    name = "move_base"
    description = (
        "Drive the mobile base immediately by one displacement in the base's own frame: d_x metres forward, "
        "d_y metres to the left, d_yaw degrees counter-clockwise. The arm keeps its pose relative to the base. "
        "Omitted values are zero; all-zero is a no-op. Returns selected calibrated RGB-D images, the actual base "
        "displacement and the real gripper pose; blocked drives can stop short. All cameras ride on the robot, "
        "so the scene shifts in the images after a drive."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "d_x": {"type": "number", "default": 0, "description": "Forward metres"},
            "d_y": {"type": "number", "default": 0, "description": "Left metres"},
            "d_yaw": {"type": "number", "default": 0, "description": "Counter-clockwise degrees"},
        },
        "required": [],
        "additionalProperties": False,
    }

    async def __call__(self, ctx, arguments):
        async with motion.waypoint_lock:
            stopped = await motion.prepare(ctx, action=True)
            if stopped is not None:
                return stopped
            return await self.run(ctx, arguments)

    async def run(self, ctx, args):
        import math

        d = {k: float(args.get(k, 0)) for k in ("d_x", "d_y", "d_yaw")}
        if not all(math.isfinite(v) for v in d.values()):
            raise ValueError("Base deltas must be finite numbers")
        octx = ObservationContext(ctx)
        if not any(d.values()):
            return await octx.snap("move_base did not run: all-zero deltas.")
        before = await motion.robot()
        prev = before.get("update_seq", -1)
        ctx._via_pending = prev
        await send_command({"base_move": d})
        stopped = await _wait_ack(ctx, prev, "Base move", "the drive")
        if stopped is not None:
            return stopped
        env = (await fetch_sim_json("env.json")) or {}
        after = await motion.robot()
        b0, b1 = before.get("base") or {}, after.get("base") or {}
        moved = {}
        if b0 and b1:
            dyaw = (b1["yaw"] - b0["yaw"] + math.pi) % (2 * math.pi) - math.pi
            moved = {
                "d_pos_world_m": [round(b1["position"][i] - b0["position"][i], 4) for i in range(2)],
                "d_yaw_deg": round(math.degrees(dyaw), 2),
            }
        note = "\n" + EPISODE_OVER if env.get("episode_over") else ""
        return await octx.snap(
            "Executed move_base.\nActual base displacement: "
            + json.dumps(moved)
            + "\n"
            + motion.proprio_text(await motion.real_pose(ctx))
            + note
        )


async def _wait_ack(ctx, prev, what, resend="it"):
    import asyncio, time

    stalled, last, checked = 0, -1, time.monotonic()
    while (await motion.robot()).get("update_seq", -1) <= prev:
        await asyncio.sleep(0.2)
        if time.monotonic() - checked < 15:
            continue
        checked = time.monotonic()
        env = (await fetch_sim_json("env.json")) or {}
        if env.get("episode_over"):
            return [text(EPISODE_OVER)]
        used = env.get("sim_steps_used", -1)
        stalled = stalled + 1 if used == last else 0
        last = used
        if stalled >= 4:
            raise RuntimeError(
                f"{what} unacknowledged: simulator stopped progressing. Use observe to check; do not resend {resend}."
            )
    ctx._via_pending = None
    return None


TOOLS = {
    t.name: t
    for t in (
        Observe(),
        CameraRaw(),
        CameraViews(),
        motion.GetProprio(),
        SetPose(),
        SetGripper(),
        MoveBase(),
        EndEpisode(),
    )
}
