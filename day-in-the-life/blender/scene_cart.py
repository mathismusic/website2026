"""The coaster cart the viewer rides in, with the rider's forearms, hands and knees.

Run:  blender -b --factory-startup -P blender/scene_cart.py   (-> cart.glb)

Origin = centre of the track at rail-top height; the cart faces +Y (glTF -Z).
The empty "Eye" marks the rider's eye position; the web camera sits there.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy

import avatar
from shapes import PALETTE, box, cylinder, limb

RAIL_X = 0.40  # rails at +-RAIL_X; must match RAIL_HALF_GAUGE in web/main.js
EYE = (0, -0.15, 1.12)

PALETTE.update({"coaster": (0.80, 0.30, 0.22), "seat": (0.20, 0.20, 0.24), "wheel": (0.15, 0.15, 0.17),
                "bar": (0.85, 0.85, 0.82)})


def axle_cylinder(name, center, radius, length, mat):
    """Cylinder lying along X."""
    obj = cylinder(name, center, radius, length, mat)
    obj.rotation_euler = (0, math.pi / 2, 0)
    return obj


def build_cart():
    box("Chassis", (0, 0, 0.17), (0.90, 1.20, 0.22), "coaster")
    box("Seat", (0, -0.12, 0.34), (0.70, 0.50, 0.12), "seat")
    box("SeatBack", (0, -0.42, 0.65), (0.70, 0.10, 0.60), "seat")
    box("Nose", (0, 0.50, 0.45), (0.86, 0.20, 0.42), "coaster")
    for i, (x, y) in enumerate([(-RAIL_X, -0.4), (RAIL_X, -0.4), (-RAIL_X, 0.4), (RAIL_X, 0.4)]):
        axle_cylinder(f"Wheel{i}", (x, y, 0.06), 0.06, 0.06, "wheel")
    axle_cylinder("LapBar", (0, 0.14, 0.66), 0.025, 0.62, "bar")
    for s in (-1, 1):
        cylinder(f"LapBarPost{'LR'[s > 0]}", (s * 0.31, 0.14, 0.52), 0.02, 0.28, "bar")

    # The rider, as seen from their own eyes: thighs, knees, forearms, hands on the bar.
    for s, side in ((-1, "L"), (1, "R")):
        limb(f"RiderThigh{side}", (s * 0.10, -0.20, 0.47), (s * 0.12, 0.24, 0.50), 0.065, "pants")
        limb(f"RiderShin{side}", (s * 0.12, 0.24, 0.50), (s * 0.12, 0.30, 0.18), 0.05, "pants")
        limb(f"RiderForearm{side}", (s * 0.24, -0.10, 0.62), (s * 0.19, 0.11, 0.68), 0.04, "skin")
        limb(f"RiderHand{side}", (s * 0.19, 0.11, 0.68), (s * 0.18, 0.19, 0.66), avatar.HAND_RADIUS, "skin")

    eye = bpy.data.objects.new("Eye", None)
    eye.location = EYE
    bpy.context.scene.collection.objects.link(eye)


if __name__ == "__main__":
    avatar.reset_scene()
    build_cart()
    avatar.export("cart")
