"""Humanoid treadmill cell: IsaacGymEnvs' MJCF humanoid (nv_humanoid.xml: capsules and spheres; glossy white
with orange head, hands and feet) running on a treadmill. The page poses each body from the treadmill replay
(tools/export_humanoid.py) and scrolls the belt texture by the replay's belt distance.

Run:  blender -b --factory-startup -P blender/scene_humanoid.py   (-> humanoid.glb)

Z-up, +x = the running direction, z = 0 = the belt's top (the sim's ground); the page raises the cell by
BELT_TOP. Each body sits at the origin with its geoms in its own MJCF body frame, so a recorded body pose
places it directly (the same scheme as the robot cell).
"""
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
import numpy as np
from mathutils import Vector

import avatar
from scene_robot import box, join_selected, orange, pbr, steel
from shapes import capsule, ellipsoid

MJCF = Path(__file__).resolve().parent.parent / "robot_source" / "humanoid" / "nv_humanoid.xml"
BELT_TOP = 0.14  # belt surface above the floor; must match main.js
# The belt covers the feet's reach in the treadmill frame (heel/toe x -1.10..+0.61, y -0.36..+0.50).
BELT_LENGTH = 2.4
BELT_WIDTH = 1.1
BELT_X = -0.25  # belt centre along the run
TILE = 1.2  # belt texture repeat in metres: one mark per tile reads as forward motion at 9 m/s (no wagon-wheel)
ORANGE = {"head", "right_hand", "left_hand", "right_foot", "left_foot"}
FLOOR_Z = -BELT_TOP
FRONT = BELT_X + BELT_LENGTH / 2  # front end of the belt


def floats(s):
    return Vector([float(x) for x in s.split()])


def build_humanoid():
    white = pbr("humanoid_white", (0.80, 0.80, 0.78), 0.30, coat=1.0)
    for body in ET.parse(MJCF).getroot().iter("body"):
        name, mat = body.get("name"), orange() if body.get("name") in ORANGE else white
        parts = []
        for g in body.findall("geom"):
            r = float(g.get("size").split()[0])
            if g.get("type") == "sphere":
                parts.append(ellipsoid(f"g_{g.get('name')}", floats(g.get("pos", "0 0 0")), (r, r, r), mat))
            else:  # the default class's capsule, given by fromto
                f = floats(g.get("fromto"))
                parts.append(capsule(f"g_{g.get('name')}", f[:3], f[3:], r, mat))
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        join_selected(name)


def belt_texture(path, w=1024, h=64, seed=5):
    """Black rubber, one TILE along u: fine grain and one light cross mark. Saved as a JPEG."""
    rng = np.random.default_rng(seed)
    u = np.arange(w) / w
    t = 0.05 + 0.04 * rng.random((h, w)) + np.where(np.abs(u - 0.5) < 0.015, 0.5, 0.0)[None, :]
    img = bpy.data.images.new("belt", w, h)
    rgb = np.repeat(np.clip(t, 0, 1)[..., None], 3, axis=2)
    img.pixels.foreach_set(np.concatenate([rgb, np.ones((h, w, 1))], axis=2).astype(np.float32).ravel())
    img.filepath_raw, img.file_format = str(path), "JPEG"
    img.save()
    return img


def build_treadmill():
    belt_mat = pbr("belt", (1, 1, 1), 0.85)
    tex = belt_mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = belt_texture(Path(tempfile.gettempdir()) / "belt.jpg")
    belt_mat.node_tree.links.new(tex.outputs["Color"], belt_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    belt = box("Belt", (BELT_X, 0, -0.01), (BELT_LENGTH, BELT_WIDTH, 0.02), belt_mat)
    uv = belt.data.uv_layers.active  # the cube's own layer (a second layer would not be the one exported)
    for loop in belt.data.loops:  # u in tiles along the run (the page offsets it), v across
        co = belt.data.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = ((co.x - (BELT_X - BELT_LENGTH / 2)) / TILE, co.y / BELT_WIDTH + 0.5)

    dark = pbr("treadmill_dark", (0.03, 0.03, 0.035), 0.5)
    deck_h = BELT_TOP - 0.02
    box("Deck", (BELT_X + 0.05, 0, FLOOR_Z + deck_h / 2), (BELT_LENGTH + 0.3, BELT_WIDTH + 0.08, deck_h), dark, bevel=0.01)
    for side in (-1, 1):  # aluminium side boards to step on, and an upright to the console
        box(f"SideBoard{side:+d}", (BELT_X, side * (BELT_WIDTH / 2 + 0.08), 0.0), (BELT_LENGTH + 0.2, 0.14, 0.03), steel(), bevel=0.006)
        box(f"Upright{side:+d}", (FRONT + 0.2, side * 0.66, 0.6), (0.06, 0.06, 1.2), steel(), bevel=0.006)
    box("MotorHood", (FRONT + 0.2, 0, FLOOR_Z + 0.15), (0.4, BELT_WIDTH + 0.3, 0.3), dark, bevel=0.02)
    box("HoodStripe", (FRONT + 0.06, 0, FLOOR_Z + 0.302), (0.04, BELT_WIDTH + 0.2, 0.004), orange())
    box("Handlebar", (FRONT + 0.2, 0, 1.05), (0.05, 1.38, 0.05), steel(), bevel=0.006)
    box("Console", (FRONT + 0.2, 0, 1.28), (0.12, 0.9, 0.3), dark, bevel=0.02)
    box("ConsoleScreen", (FRONT + 0.135, 0, 1.30), (0.01, 0.4, 0.18), pbr("console_screen", (0.05, 0.45, 0.9), 0.2, glow=2.0))
    box("FloorMat", (BELT_X + 0.2, 0, FLOOR_Z + 0.004), (3.6, 2.0, 0.008), pbr("mat", (0.035, 0.04, 0.045), 0.9), bevel=0.004)


if __name__ == "__main__":
    avatar.reset_scene()
    build_humanoid()
    build_treadmill()
    avatar.export("humanoid")
