"""Teleoperating the Franka with Quest hand tracking (Open-Teach): the right wrist drives the gripper 1:1 and a
clenched fist closes it. The clip replays the recorded teleop demo (web/assets/teleop_demo.json, written by
tools/export_robot_demo.py) from the operator's side.

Everything is in the robot base frame (Z-up, x toward the table, y the robot's left), so the page plays the clip
inside the robot cell's group, on the same clock as the robot replay: clip time = demo time.

He stands beside the robot (OFFSET to its left), facing the same way, and makes the same motion in free air:
right wrist = the recorded panda_hand position + OFFSET (Open-Teach maps the wrist to the gripper 1:1, no scale),
the hand pointing along the gripper's heading, tilted down. The raw hand tracking was not recorded, so the rest
of the body is authored around that wrist: feet planted, hips drifting toward the (smoothed) hand, the trunk
leaning only as far as the reach needs, the head turned to the hand, the left arm relaxed. The fist closes over
0.3 s, crossing Open-Teach's close threshold (0.6) at the recorded gripper command, and opens likewise (0.4).
"""
import json
import math
from pathlib import Path

import numpy as np
from mathutils import Vector

import avatar
from avatar import FWD, UP
from scene_robot import BENCH_HEIGHT

DEMO = json.loads((Path(__file__).resolve().parent.parent / "web" / "assets" / "teleop_demo.json").read_text())
OFFSET = np.array([0.0, 1.10, 0.0])         # he stands 1.1 m to the robot's left
FEET = np.array([0.20, 0.35]) + OFFSET[:2]  # midway between his feet; each foot 0.12 m to the side
FLOOR = -BENCH_HEIGHT                       # the robot base sits on the bench
FACE = Vector((1, 0, 0))                    # he faces the table, like the robot
SMOOTH = 0.6                                # s, time constant of the hand the body and head follow
SWAY_GAIN, SWAY_MAX = 0.5, 0.12             # hips drift half-way toward the smoothed hand, at most 12 cm
REACH = 0.9 * (avatar.UPPER_ARM + avatar.LOWER_ARM)  # shoulder-to-wrist the trunk leans to keep within
MAX_LEAN = 0.35                             # rad
HAND_TILT = math.atan(0.36)                 # the hand points ~20 deg below the gripper's heading
LENGTH = (DEMO["frames"] - 1) / DEMO["fps"]
TELEOP_FRAMES = math.ceil(LENGTH * avatar.FPS)  # key f is demo time f / FPS (the last key holds the end)
SEG = dict(avatar.TRUNK)


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def low_pass(x, fps):
    """First-order low-pass with time constant SMOOTH, starting settled on the first sample."""
    a, out = 1 - math.exp(-1 / (fps * SMOOTH)), [x[0]]
    for v in x[1:]:
        out.append(out[-1] + a * (v - out[-1]))
    return np.array(out)


def flat(v):
    return Vector((v.x, v.y, 0)).normalized()


def shoulder(hips, lean, side):
    """Shoulder position with the hips upright at `hips` and spine/chest leaning along `lean`, facing FACE
    (the same chain avatar.solve builds)."""
    chest = hips + SEG["hips"] * UP + SEG["spine"] * lean
    turn = (avatar.frame(lean, FACE) @ avatar.frame(UP, FWD).inverted()).to_quaternion()
    return chest + turn @ avatar.side_vec(side, avatar.SHOULDER)


def lean_needed(hips, toward, wrist):
    """Smallest lean toward `toward` (bisection) that brings the right shoulder within REACH of the wrist."""
    fits = lambda a: (shoulder(hips, avatar.turn(UP, toward, a), "right") - wrist).length <= REACH
    if fits(0.0):
        return 0.0
    lo, hi = 0.0, MAX_LEAN
    for _ in range(30):
        lo, hi = (lo, (lo + hi) / 2) if fits((lo + hi) / 2) else ((lo + hi) / 2, hi)
    return hi


def envelope(x, half):
    """A smooth curve never below x: the running max over +-half samples, then the running mean over the same
    window (every max in the window covers the centre sample)."""
    idx = lambda i: range(max(i - half, 0), min(i + half, len(x) - 1) + 1)
    peak = np.array([max(x[j] for j in idx(i)) for i in range(len(x))])
    return np.array([peak[list(idx(i))].mean() for i in range(len(x))])


# ---- everything that depends on the whole recording, at the demo's own rate ----
FPS_DEMO = DEMO["fps"]
TIMES = np.arange(DEMO["frames"]) / FPS_DEMO
_hand = np.array(DEMO["poses"]).reshape(DEMO["frames"], len(DEMO["bodies"]), 7)[:, DEMO["bodies"].index("panda_hand")]
WRIST = np.stack([_hand[:, 0], -_hand[:, 2], _hand[:, 1]], axis=1) + OFFSET  # Y-up -> Z-up
_qx, _qy, _qz, _qw = _hand[:, 3], -_hand[:, 5], _hand[:, 4], _hand[:, 6]
HEADING = np.unwrap(np.arctan2(2 * (_qx * _qy + _qz * _qw), 1 - 2 * (_qy ** 2 + _qz ** 2)))  # of the hand's +x
SMOOTH_WRIST = low_pass(WRIST, FPS_DEMO)
_sway = SWAY_GAIN * (SMOOTH_WRIST[:, :2] - FEET)
_sway *= np.minimum(1, SWAY_MAX / np.linalg.norm(_sway, axis=1))[:, None]
HIPS = np.column_stack([FEET + _sway, np.full(len(TIMES), FLOOR + avatar.STAND_HIPS_Z - 0.03)])  # knees soft
LEAN = envelope([lean_needed(Vector(h), flat(Vector(s) - Vector(h)), Vector(w))
                 for h, s, w in zip(HIPS, SMOOTH_WRIST, WRIST)], round(0.3 * FPS_DEMO))
_flips = np.flatnonzero(np.diff(DEMO["grip_command"])) + 1
assert DEMO["grip_command"][0] == 1 and len(_flips) == 2, "expected open -> close -> open"
T_CLOSE, T_OPEN = _flips / FPS_DEMO


def grip(t):
    """Fist closure: crosses 0.6 at the close command and 0.4 at the open command (Open-Teach's hysteresis)."""
    return smoothstep((t - T_CLOSE + 0.18) / 0.3) - smoothstep((t - T_OPEN + 0.17) / 0.3)


def teleop_pose(t):
    """Pose at clip fraction t in [0, 1]."""
    s = min(t * TELEOP_FRAMES / avatar.FPS, LENGTH)  # demo time
    at = lambda a: Vector([np.interp(s, TIMES, a[:, i]) for i in range(a.shape[1])])
    hips, wrist, seen = at(HIPS), at(WRIST), at(SMOOTH_WRIST)
    lean = avatar.turn(UP, flat(seen - hips), float(np.interp(s, TIMES, LEAN)))
    eyes = hips + SEG["hips"] * UP + (SEG["spine"] + SEG["chest"] + SEG["neck"]) * lean + 0.12 * UP
    look = seen - eyes
    pitch = math.atan2(-look.z, look.xy.length)
    head = (avatar.turn(UP, flat(look), pitch / 2), flat(look))  # the eyes do the other half

    psi = float(np.interp(s, TIMES, HEADING))
    hand_dir = Vector((math.cos(psi) * math.cos(HAND_TILT), math.sin(psi) * math.cos(HAND_TILT), -math.sin(HAND_TILT)))
    left_wrist = shoulder(hips, lean, "left") + Vector((0.05, 0.04, -0.44))  # hanging, elbow a little bent
    left_dir = Vector((0.15, 0.05, -1)).normalized()
    limbs = {"rightArm": (wrist + avatar.HAND * hand_dir, hand_dir, Vector((0, -0.6, -1))),
             "leftArm": (left_wrist + avatar.HAND * left_dir, left_dir, Vector((-1, 0.3, 0)))}
    foot_dir = Vector((0.12, 0, -0.03)).normalized()
    for side, dy in (("right", -0.12), ("left", 0.12)):
        ankle = Vector((FEET[0], FEET[1] + dy, FLOOR + avatar.ANKLE))
        limbs[side + "Leg"] = (ankle + avatar.FOOT * foot_dir, foot_dir, Vector((1, dy, 0)))
    return {"hips": hips,
            "trunk": {"hips": (UP, FACE), "spine": (lean, FACE), "chest": (lean, FACE), "neck": (lean, FACE), "head": head},
            "limbs": limbs,
            "grip": {"right": grip(s)}}
