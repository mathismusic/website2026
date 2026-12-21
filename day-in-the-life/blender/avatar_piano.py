"""The 'piano' clip: Krishna seated at the grand, playing the transcribed passage from the hand plan
(blender/piano_hands.json, written by tools/piano_hands.py: each wrist's position and each fingertip's target at 60 Hz,
in the piano's glTF frame). build_avatar.py records it.

Authored in the piano's frame, which is the avatar's own (Blender: Z-up, the player at -y facing +y toward the keys; the
page parents the avatar to the piano's group). Hips on the stool (its 'seat' node + SEAT_DEPTH), the trunk leaning in a
little and swaying with the hands, the head on the keys; hands from hand_ik.py (the wrists on the plan's, every pressing
fingertip on its key, idle ones kept above the keys); right foot on the sustain pedal, its heel on the floor, pressing
the pedal PEDAL_DIP during the plan's pedal spans; left foot flat on the floor.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from mathutils import Vector

import avatar
import hand_ik
from avatar import FWD, UP, turn

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "blender" / "piano_hands.json"
sys.path.insert(0, str(ROOT / "tools"))
from piano_hands import read_keys  # noqa: E402  (the key layout, read from piano.glb, the same way the plan was)

SEAT = Vector((0, -0.48, 0.50))             # the stool top (piano.glb 'seat', Blender frame)
HIPS = SEAT + Vector((0, 0, avatar.SEAT_DEPTH))
LEAN = 0.12                                 # rad: the trunk leans in toward the keys
SWAY = 0.15                                 # rad per metre the hands' midpoint is off centre: the trunk tilts after them
PEDAL_HINGE = Vector((0.06, 0.265, 0.097))  # 'pedal_sustain' (its top surface at the hinge)
PEDAL_LEVER = 0.08                          # m: the ball of the foot presses this far in front of the hinge
PEDAL_DIP = 0.010                           # m: how far it pushes the pedal down there
PEDAL_ANGLE = math.asin(PEDAL_DIP / PEDAL_LEVER)  # rad about x: what the page turns pedal_sustain by (0.1253)
PEDAL_RAMP = 0.06                           # s to press or lift
BALL, HEEL = 0.135, -0.06                   # m along the rest foot from the ankle: the shoe sole's ball and heel
LEFT_TOE = Vector((-0.17, 0.05, avatar.TOE_HEIGHT))  # left foot flat on the floor, beside the pedals
FORWARD, DOWN = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])  # the hands point at the keys, palms down
ELBOW_POLE = {"left": Vector((-0.6, -0.4, -1)), "right": Vector((0.6, -0.4, -1))}


def floor_from_keys(keys):
    """Key-top height under a point (Blender frame): a black key's top over its footprint, a white key's over the
    rest of the keyboard, the key slip's in front of it."""
    black = [(k["x"], k["front"], k["top"]) for k in keys.values() if k["black"]]
    white_top = max(k["top"] for k in keys.values() if not k["black"])
    front = max(k["front"] for k in keys.values() if not k["black"])
    lo = min(k["x"] for k in keys.values()) - 0.0125
    hi = max(k["x"] for k in keys.values()) + 0.0125

    def floor(p):
        x, z = p[0], -p[1]  # back to glTF: keys run along x, their fronts at +z
        if z > front or not lo <= x <= hi:
            return white_top - 0.015
        for bx, bfront, btop in black:  # a black key's footprint with a margin, so fingertips keep off its edges
            if abs(x - bx) < 0.0065 + 0.004 and z < bfront + 0.006:
                return btop
        return white_top
    return floor


def pedal_foot(press):
    """Right foot on the sustain pedal, the shoe's ball on the plate PEDAL_LEVER in front of the hinge (pushed down
    press * PEDAL_DIP) and its heel on the floor: (toe tip, foot direction). The foot pitches up by phi about x; the
    ball and heel (on the rest sole, ANKLE below the ankle) fix phi and the ankle."""
    top = PEDAL_HINGE.z - press * PEDAL_DIP
    phi = math.asin(top / (BALL - HEEL))
    s, c = math.sin(phi), math.cos(phi)
    lift = lambda y, z: Vector((0, y * c - z * s, y * s + z * c))  # noqa: E731  (a rest-frame offset, pitched up)
    ankle_z = -lift(HEEL, -avatar.ANKLE).z
    ball = Vector((PEDAL_HINGE.x, PEDAL_HINGE.y - PEDAL_LEVER, top))
    ankle = Vector((ball.x, ball.y - lift(BALL, -avatar.ANKLE).y, ankle_z))
    d = lift(avatar.FOOT_DIR.y, avatar.FOOT_DIR.z).normalized()
    return ankle + avatar.FOOT * d, d


def pedal_press(t, spans):
    """0..1: how far the pedal is down at time t (s), ramping PEDAL_RAMP in and out of each span."""
    ramp = lambda x: min(max(x, 0.0), 1.0)  # noqa: E731
    return max([ramp((t - on) / PEDAL_RAMP) * ramp((off - t) / PEDAL_RAMP + 1) for on, off in spans], default=0.0)


def to_vector(a):
    return Vector(tuple(float(v) for v in a))


def plan_sample(plan, k, fps=avatar.FPS):
    """The first plan sample at or after clip key k."""
    return min(math.ceil(k * plan["fps"] / fps - 1e-9), plan["frames"] - 1)


def solve_hands(plan, floor, frames, fps=avatar.FPS):
    """Both hands at the clip's keys (fps): {hand: [(wrist, R_hand, angles), ...]}; key k uses the first plan sample at
    or after k / fps (so a key just after an onset already presses). hand_ik keeps every pressing fingertip on its
    target and the wrist within a centimetre of the plan's."""
    samples = [plan_sample(plan, k, fps) for k in range(frames + 1)]
    out = {}
    for hand, side in (("L", "left"), ("R", "right")):
        res = hand_ik.solve_plan(avatar.hand_model(side), plan, hand, samples, FORWARD, DOWN, floor=floor)
        out[hand] = [(w, R, angles) for w, R, angles, *_ in res]
    return out


def arm_limb(side, wrist, R, angles):
    """avatar.solve's arm limb and finger spec for a hand_ik solution."""
    model = avatar.hand_model(side)
    hand_dir = to_vector(R @ model["axis_rest"])
    limb = (to_vector(wrist) + avatar.HAND * hand_dir, hand_dir, ELBOW_POLE[side], to_vector(R @ model["palm"]))
    return limb, {d: tuple(float(a) for a in angles[d]) for d in hand_ik.DIGITS}


def body(hands_mid, press):
    """Trunk, head and legs: leaning in, tilted toward the hands, the head on them, the feet as above."""
    tilt = SWAY * (hands_mid.x - HIPS.x)
    up = (turn(UP, FWD, LEAN) + Vector((math.sin(tilt), 0, 0))).normalized()
    trunk = {"hips": (UP, FWD)}
    for name in ("spine", "chest", "neck"):
        trunk[name] = (up, FWD - FWD.dot(up) * up)
    neck_top = HIPS + sum((length * (UP if name == "hips" else up) for name, length in avatar.TRUNK[:4]), Vector())
    look = (hands_mid - neck_top).normalized()
    ahead = Vector((look.x, look.y, 0)).normalized()
    pitch = math.atan2(-look.z, look.xy.length)
    trunk["head"] = (turn(UP, ahead, 0.6 * pitch), turn(ahead, -UP, 0.6 * pitch))  # the eyes do the rest
    toe, foot_dir = pedal_foot(press)
    level = lambda side: avatar.side_vec(side, Vector((-1, 0, 0)))  # noqa: E731  (the foot's inner side stays level)
    legs = {"rightLeg": (toe, foot_dir, Vector((0.3, 1, 0.4)), level("right")),
            "leftLeg": (LEFT_TOE, avatar.FOOT_DIR, Vector((-0.3, 1, 0.4)), level("left"))}
    return trunk, legs


def clip(plan_path=PLAN):
    """(pose function over t in [0, 1], frames) for avatar.record_clip, at avatar.FPS over the plan's duration."""
    plan = json.loads(Path(plan_path).read_text())
    frames = round(plan["duration"] * avatar.FPS)
    hands = solve_hands(plan, floor_from_keys(read_keys()), frames)

    def pose(t):
        k = min(round(t * frames), frames)
        limbs, fingers = {}, {}
        for hand, side in (("L", "left"), ("R", "right")):
            limbs[side + "Arm"], fingers[side] = arm_limb(side, *hands[hand][k])
        mid = (to_vector(hands["L"][k][0]) + to_vector(hands["R"][k][0])) / 2 + Vector((0, 0.10, -0.05))
        trunk, legs = body(mid, pedal_press(k / avatar.FPS, plan["pedal"]))
        limbs.update(legs)
        return {"hips": HIPS, "trunk": trunk, "limbs": limbs, "fingers": fingers}

    return pose, frames
