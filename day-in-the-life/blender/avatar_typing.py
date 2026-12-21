"""The 'typing' clip: Krishna at his desk typing the desk caption, keystroke by keystroke, from the hand plan
(blender/typing_hands.json, written by tools/typing_hands.py: each wrist's position and each fingertip's target at 60 Hz,
in the desk scene's glTF frame), then resting his hands on the home row; one ride lap long. build_avatar.py records it.

Authored in the desk scene's frame, which is the avatar's own (Blender: Z-up, the typist facing +y). Seated as before
(scene_desk: hips on the chair, feet on the floor), the head on the screen; the hands from hand_ik.py, the same
fingertip IK as the piano's (the wrists on the plan's, every pressing fingertip on its key, idle ones above the keys).
"""
import json
import math
import sys
from pathlib import Path

from mathutils import Vector

import avatar
import avatar_piano
import scene_desk
from avatar import FWD, UP, turn

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "blender" / "typing_hands.json"
sys.path.insert(0, str(ROOT / "tools"))
from typing_hands import read_keys  # noqa: E402  (the key tops, read from desk.glb, the same way the plan was)

LEAN = 0.08                                   # rad: the trunk leans in a little toward the keyboard
SCREEN = Vector(scene_desk.SCREEN_CENTRE)     # where he looks
ELBOW_POLE = {"left": Vector((-0.4, -0.5, -1)), "right": Vector((0.4, -0.5, -1))}


def floor_from_keys(keys):
    """Height under a point (Blender frame) the idle fingertips stay above: the key tops over the keyboard (all level,
    no typing angle), the desk elsewhere."""
    xs = [p[0] for p in keys.values()]
    zs = [p[2] for p in keys.values()]  # glTF z: rows run towards the typist (+z)
    top = max(p[1] for p in keys.values())
    lo_x, hi_x, lo_z, hi_z = min(xs) - 0.02, max(xs) + 0.02, min(zs) - 0.012, max(zs) + 0.012

    def floor(p):
        x, z = p[0], -p[1]
        return top if lo_x <= x <= hi_x and lo_z <= z <= hi_z else scene_desk.DESK_TOP
    return floor


def body():
    """Trunk upright, leaning in a little; the head on the screen; the legs as in the desk scene."""
    up = turn(UP, FWD, LEAN)
    trunk = {"hips": (UP, FWD), "spine": (up, FWD - FWD.dot(up) * up), "chest": (up, FWD - FWD.dot(up) * up),
             "neck": (up, FWD - FWD.dot(up) * up)}
    neck_top = Vector(scene_desk.HIPS) + sum((length * (UP if name == "hips" else up) for name, length in avatar.TRUNK[:4]), Vector())
    look = (SCREEN - neck_top).normalized()
    pitch = math.atan2(-look.z, look.xy.length)
    trunk["head"] = (turn(UP, FWD, 0.6 * pitch), turn(FWD, -UP, 0.6 * pitch))
    legs = {}
    for side in ("left", "right"):
        m = lambda v: avatar.side_vec(side, v)  # noqa: E731
        legs[side + "Leg"] = (m(scene_desk.TOE), avatar.FOOT_DIR, m(scene_desk.KNEE_POLE))
    return trunk, legs


def clip(plan_path=PLAN):
    """(pose function over t in [0, 1], frames) for avatar.record_clip, at avatar.FPS over the plan's duration."""
    plan = json.loads(Path(plan_path).read_text())
    frames = round(plan["duration"] * avatar.FPS)
    hands = avatar_piano.solve_hands(plan, floor_from_keys(read_keys()), frames)
    trunk, legs = body()

    def pose(t):
        k = min(round(t * frames), frames)
        limbs, fingers = dict(legs), {}
        for hand, side in (("L", "left"), ("R", "right")):
            (tip, tip_dir, _, palm), fingers[side] = avatar_piano.arm_limb(side, *hands[hand][k])
            limbs[side + "Arm"] = (tip, tip_dir, ELBOW_POLE[side], palm)
        return {"hips": Vector(scene_desk.HIPS), "trunk": trunk, "limbs": limbs, "fingers": fingers}

    return pose, frames
