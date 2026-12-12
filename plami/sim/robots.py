"""Robot specs by name: joints, cameras, named arm configurations and the guide's robot paragraph."""

import math

SPECS = {
    "pandaomron": {
        "name": "pandaomron",
        "kind": "mobile manipulator (an arm on a mobile base)",
        "base": True,
        "text": (
            "The base moves forward, sideways or turns in place; its footprint is 0.7 m by 0.5 m, and the position the tools report "
            "is 0.15 m behind its front edge, so it can stop about 0.2 m from a counter. The arm reaches about 0.8 m from the "
            "reported base position and lifts the fingertip to at least 1.6 m; anything farther needs the base to move first. The gripper "
            "opens 8 cm at most. The reported fingertip midpoint lies between the finger pads, about 1 cm short of the fingertips and 3 cm in "
            "front of the palm (fingers about 4 cm long): put the part to grasp at that point. All cameras ride on the robot: the two agentview cameras look forward from the base, the wrist "
            "camera moves with the gripper, and the arm can block the base cameras."
        ),
        "joints": [
            ("shoulder rotation", -166, 166),
            ("shoulder tilt", -101, 101),
            ("upper-arm roll", -166, 166),
            ("elbow", -176, -4),
            ("forearm roll", -166, 166),
            ("wrist tilt", -1, 215),
            ("wrist roll", -166, 166),
        ],
        "jaw_axis": [1, 0, 0],
        "cameras": {"agentview": 60.0, "agentview_right": 60.0, "wrist": 75.0},
        "floor_reach_m": 0.3,
        "poses": {
            "home": {
                "joints": [-0.01612974, -1.03446714, -0.02397936, -2.27550888, 0.03932365, 1.51639493, 0.69615947],
                "hand": "0.25 m ahead of the base centre, 1.29 m up, pointing down; blocks part of both base cameras",
            },
            "clear": {
                "joints": [-0.0573, -1.6593, -0.0831, -1.322, 0.0724, 0.8265, 0.6437],
                "look": {"joint": 5, "mid": 0.8265, "up": 1.4265, "down": 0.2265},
                "look_default": "mid",
                "hand": "0.31 m behind the base centre, 1.42 m up, between the base cameras and just behind their lens plane",
            },
        },
    },
    "franka_robotiq": {
        "name": "franka_robotiq",
        "kind": "robot arm with a parallel gripper",
        "base": False,
        "text": (
            "The arm is a Franka with a two-finger Robotiq gripper, on a fixed base at a table; it reaches about 0.85 m from its base. The gripper opens 8.5 cm at most. "
            "The reported position is the point midway between the fingertips when they are closed. With the gripper open the fingertips end about 1.3 cm short of it; the pads are about 4 cm long: put the part to grasp between the pads. "
            "Two cameras: a fixed camera over the robot's left shoulder looking down at the table, and a wrist camera on the gripper that moves with it. The wrist camera sees the table from the opposite side to the shoulder camera. With the gripper pointing down at yaw 0, the right of the wrist image is the robot's left, and the top of the image is nearer the robot. For example, an object on the right in the shoulder image appears on the left in the wrist image. Turning the gripper turns the wrist image with it."
        ),
        "joints": [
            ("shoulder rotation", -166, 166),
            ("shoulder tilt", -101, 101),
            ("upper-arm roll", -166, 166),
            ("elbow", -176, -4),
            ("forearm roll", -166, 166),
            ("wrist tilt", -1, 215),
            ("wrist roll", -166, 166),
        ],
        "jaw_axis": [0, 1, 0],
        "cameras": {
            "agentview": 2 * math.degrees(math.atan(360 / 500.0)),
            "wrist": 2 * math.degrees(math.atan(360 / 666.67)),
        },
        "box_query_timeout_s": 10,
        "image_size": "398x224/796x448",
        "cameras_sentence": "Two cameras: a fixed camera over the robot's left shoulder looking down at the table, and a wrist camera on the gripper that moves with it. The wrist camera sees the table from the opposite side to the shoulder camera. With the gripper pointing down at yaw 0, the right of the wrist image is the robot's left, and the top of the image is nearer the robot. For example, an object on the right in the shoulder image appears on the left in the wrist image. Turning the gripper turns the wrist image with it.",
        "opening": "Franka arm with a two-finger gripper",
        "floor_reach_m": None,
        "poses": {
            "home": {"joints": [0.0, -0.6283185307179586, 0.0, -2.5132741228718345, 0.0, 1.8849555921538759, 0.0]},
            "clear": {"joints": [1.0647, -0.0175, 0.8552, -1.9373, -0.6807, 1.0123, -1.0996]},
        },
    },
}


def joint_ranges_sentence(joints) -> str:
    """The guide sentence listing the arm's joint ranges in degrees."""
    parts = [f"{n} ±{hi}" if lo == -hi else f"{n} {lo} to {hi}" for n, lo, hi in joints]
    words = {7: "seven", 6: "six"}.get(len(joints), str(len(joints)))
    return f"The arm has {words} joints with these ranges in degrees: " + ", ".join(parts) + "."


def spec(name: str, joints: bool = True) -> dict:
    """The spec with the guide paragraph composed."""
    if name not in SPECS:
        raise KeyError(f"unknown robot {name!r}; known: {sorted(SPECS)}")
    s = dict(SPECS[name])
    if s.get("floor_reach_m") is not None:
        a = "lifts the fingertip to at least 1.6 m; anything farther needs the base to move first."
        assert a in s["text"], "the reach sentence the floor sentence attaches to"
        s["text"] = s["text"].replace(
            a,
            f"lifts the fingertip to at least 1.6 m, but cannot bring it lower than about {s['floor_reach_m']:.1f} m above the floor; "
            "anything farther needs the base to move first. An object that falls to the floor is usually out of reach; whether it can still be "
            "picked depends on its size and how it lies, so check once, and if it cannot be reached, end the episode rather than keep trying.",
        )
    if joints and s.get("joints"):
        s["text"] = s["text"] + " " + joint_ranges_sentence(s["joints"])
    return s
