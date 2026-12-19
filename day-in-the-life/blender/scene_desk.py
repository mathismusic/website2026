"""Scene: furiously typing at a desk. Props here; the typing motion is
recorded onto the shared avatar by build_avatar.py.

Run:  blender -b --factory-startup -P blender/scene_desk.py   (props -> desk.glb)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
from mathutils import Vector

import avatar
from avatar import FWD, UP, turn
from shapes import PALETTE, box, cylinder

TYPING_FRAMES = 48  # 2 s loop

HIPS = (0, 0, 0.52)
# Right-side rest targets (left is mirrored): wrist and hand tip on the keyboard,
# toe on the floor, and elbow/knee poles that reproduce the original desk pose.
WRIST = Vector((0.11, 0.30, 0.80))
HAND_TIP = Vector((0.10, 0.39, 0.795))
ELBOW_POLE = Vector((0.02, 0.08, -0.22))
TOE = Vector((0.10, 0.54, 0.04))
KNEE_POLE = Vector((0, 0.40, -0.02))

PALETTE.update({
    "wood": (0.72, 0.52, 0.34), "metal": (0.25, 0.25, 0.27), "chair": (0.80, 0.42, 0.30),
    "keys": (0.92, 0.92, 0.90), "mug": (0.95, 0.93, 0.85), "rug": (0.62, 0.70, 0.55),
})


def typing_pose(t):
    strike = lambda n, phase: abs(math.sin(math.pi * (n * t + phase)))
    # Every frequency is an integer number of cycles per loop, so t=0 and t=1 match.
    lean = 0.02 * math.sin(2 * math.pi * 2 * t)
    nod = lean + 0.12 + 0.04 * math.sin(2 * math.pi * 5 * t) - 0.25 * max(0.0, math.sin(2 * math.pi * t)) ** 6
    pitched = lambda a: (turn(UP, FWD, a), turn(FWD, -UP, a))
    limbs = {}
    for side, n, arm_phase, hand_phase in (("left", 9, 0.0, 0.12), ("right", 10, 0.37, 0.49)):
        m = lambda v: avatar.side_vec(side, v)
        wrist = m(WRIST) + Vector((0, 0, 0.04 * strike(n, arm_phase)))
        hand_dir = turn(m(HAND_TIP) - m(WRIST), UP, 0.30 * strike(n, hand_phase))
        limbs[side + "Arm"] = (wrist + avatar.HAND * hand_dir, hand_dir, m(ELBOW_POLE))
        limbs[side + "Leg"] = (m(TOE), avatar.FOOT_DIR, m(KNEE_POLE))
    return {"hips": HIPS,
            "trunk": {"chest": pitched(lean), "neck": pitched(lean), "head": pitched(nod)},
            "limbs": limbs}


def screen_material():
    mat = bpy.data.materials.new("screen")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.55, 0.85, 1.0, 1)
    bsdf.inputs["Emission Color"].default_value = (0.55, 0.85, 1.0, 1)
    bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def build_props():
    cylinder("Rug", (0, 0.3, 0.003), 1.1, 0.006, "rug")

    box("DeskTop", (0, 0.60, 0.725), (1.30, 0.70, 0.03), "wood")
    for i, (x, y) in enumerate([(-0.6, 0.3), (0.6, 0.3), (-0.6, 0.9), (0.6, 0.9)]):
        box(f"DeskLeg{i}", (x, y, 0.355), (0.04, 0.04, 0.71), "wood")

    box("Keyboard", (0, 0.36, 0.75), (0.40, 0.13, 0.02), "keys")
    box("MonitorBody", (0, 0.80, 1.02), (0.56, 0.03, 0.34), "metal")
    box("Screen", (0, 0.784, 1.02), (0.52, 0.002, 0.30), screen_material())
    box("MonitorNeck", (0, 0.83, 0.82), (0.04, 0.03, 0.16), "metal")
    box("MonitorFoot", (0, 0.80, 0.745), (0.22, 0.14, 0.01), "metal")
    cylinder("Mug", (0.45, 0.42, 0.79), 0.04, 0.10, "mug")

    box("ChairSeat", (0, -0.02, 0.43), (0.46, 0.44, 0.05), "chair")
    box("ChairBack", (0, -0.25, 0.72), (0.46, 0.04, 0.50), "chair")
    cylinder("ChairPost", (0, -0.02, 0.21), 0.03, 0.40, "metal")
    cylinder("ChairBase", (0, -0.02, 0.02), 0.25, 0.03, "metal")


if __name__ == "__main__":
    avatar.reset_scene()
    build_props()
    avatar.export("desk")
