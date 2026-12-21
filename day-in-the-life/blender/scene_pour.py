"""Pour cell: a Franka FR3 (Illinois blue) holding a glass test tube and a Franka Panda (orange, clear-coated) holding a
glass beaker, over the task's table. The page poses every body from tools/export_pour_demo.py's replay and draws
the water (web/pour.js).

Run:  blender -b --factory-startup -P blender/scene_pour.py   (-> pour.glb)

The meshes are the sim's own (robot_source/pour/scene_meshes.json, see its README section 5): each one is
already in its body's frame, so every body is a node at the origin and a recorded body pose places it directly
(the same scheme as the robot cell). The table ("static") is in the env frame (Z-up, FR3 base at the origin).
The sim has no floor, so the stand is added in the robot cell's style, also in the env frame: a steel pedestal
under each arm base down to the floor at z = -BENCH_HEIGHT (the page raises the cell by BENCH_HEIGHT), legs and
an apron under the table, and a floor mat.
"""
import base64
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
import numpy as np

import avatar
from scene_robot import (BENCH_HEIGHT, FLOOR_Z, box, dark, dark_wood, join_selected, orange, pbr, steel, top_uv,
                         walnut_texture, wood_material)

SRC = Path(__file__).resolve().parent.parent / "robot_source" / "pour" / "scene_meshes.json"
SMOOTH_ANGLE = math.radians(30)  # edges sharper than this stay sharp; the rest is smooth-shaded
BASES = [(0.0, 0.0), (0.0, 0.8854)]  # FR3 and Panda base (x, y), both at z = 0 (README section 4)
MAT_MARGIN = 0.38  # floor mat beyond the table and the pedestal feet, as in the robot cell
ILLINOIS_BLUE = (0.0065, 0.0222, 0.0704)  # #13294B, linear


def material(body, rgb):
    """Pick a body's material from its name and the entry's sim colour (one entry per colour)."""
    if body in ("beaker", "tube"):
        mat = pbr("glass", (0.80, 0.90, 0.92), 0.05)
        mat.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.25
        return mat
    if body == "static":
        return wood_material(walnut_texture(Path(tempfile.gettempdir()) / "walnut.jpg"))
    if body.endswith("hand") and min(rgb) > 0.75:  # the hand's 42 x 42 x 23 mm box: the wrist camera (D405)
        return pbr("d405", (0.55, 0.56, 0.58), 0.4)
    panda = body.startswith("panda")
    if "hand" in body or "finger" in body:
        return dark() if panda else pbr("fr3_dark", (0.05, 0.05, 0.055), 0.4, metallic=0.3)
    return orange() if panda else pbr("fr3_blue", ILLINOIS_BLUE, 0.30, coat=1.0)  # with the orange Panda: Illinois colours


def decode(entry, q):
    """int16 xyz x mesh_q -> metres; uint32 triangle indices."""
    p = np.frombuffer(base64.b64decode(entry["mesh"]["p"]), "<i2").reshape(-1, 3) * q
    i = np.frombuffer(base64.b64decode(entry["mesh"]["i"]), "<u4").reshape(-1, 3)
    return p, i


def body_object(name, entries, q):
    """One object per body, its entries merged into one mesh with one material slot per entry."""
    verts, faces, slots = [], [], []
    for k, entry in enumerate(entries):
        p, i = decode(entry, q)
        faces.append(i + sum(len(v) for v in verts))
        verts.append(p)
        slots.append(np.full(len(i), k))
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.concatenate(verts).tolist(), [], np.concatenate(faces).tolist())
    for entry in entries:
        me.materials.append(material(name, entry["color"]))
    me.polygons.foreach_set("material_index", np.concatenate(slots).astype(np.int32))
    me.validate()  # drops the decimation's duplicate triangles (same three vertices), which the exporter rejects
    me.shade_smooth()
    me.set_sharp_from_angle(angle=SMOOTH_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def build():
    scene = json.loads(SRC.read_text())
    by_body = {}
    for entry in scene["meshes"]:
        by_body.setdefault(entry["body"].split("/")[-1], []).append(entry)  # "fr3/fr3_link0" -> "fr3_link0"
    for name in scene["body_names"] + ["static"]:
        if name in by_body:
            body_object(name, by_body[name], scene["mesh_q"])
        else:  # fr3_link8 (the flange) has no visual mesh: an empty node the page still poses
            bpy.context.collection.objects.link(bpy.data.objects.new(name, None))
    top_uv(bpy.data.objects["static"])  # the walnut boards run along the table's x
    p, _ = decode(by_body["static"][0], scene["mesh_q"])
    build_stand(p.min(0), p.max(0))


def joined(parts, name):
    """Join the parts into one object at the identity (one draw call per material)."""
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    obj = join_selected(name)
    bpy.ops.object.transform_apply(location=True)
    return obj


def build_stand(table_lo, table_hi):
    """The robot cell's pedestal (column, top plate, foot plate) under each base, its table legs and apron
    under the table (its underside is table_lo z), and a floor mat under everything; the floor is z = FLOOR_Z."""
    parts = []
    for i, (x, y) in enumerate(BASES):
        parts += [box(f"Pedestal{i}", (x, y, FLOOR_Z / 2), (0.18, 0.18, BENCH_HEIGHT - 0.04), steel(), bevel=0.01),
                  box(f"PedestalTop{i}", (x, y, -0.01), (0.26, 0.26, 0.02), steel(), bevel=0.004),
                  box(f"PedestalFoot{i}", (x, y, FLOOR_Z + 0.015), (0.42, 0.42, 0.03), steel(), bevel=0.006)]
    joined(parts, "Pedestals")

    (x0, y0, under), (x1, y1, _) = table_lo, table_hi
    cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    leg_h = under - FLOOR_Z
    parts = [box(f"TableLeg{i}", (cx + dx * (sx / 2 - 0.07), cy + dy * (sy / 2 - 0.07), FLOOR_Z + leg_h / 2),
                 (0.06, 0.06, leg_h), dark_wood(), bevel=0.006) for i, (dx, dy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)])]
    for i, (ax, ay, size) in enumerate([(0, 1, (sx - 0.2, 0.025)), (0, -1, (sx - 0.2, 0.025)),
                                        (1, 0, (0.025, sy - 0.2)), (-1, 0, (0.025, sy - 0.2))]):
        center = (cx + ax * (sx / 2 - 0.075), cy + ay * (sy / 2 - 0.075), under - 0.05)
        parts.append(box(f"Apron{i}", center, (*size, 0.09), dark_wood(), bevel=0.004))
    joined(parts, "TableFrame")

    lo = np.minimum(table_lo[:2], np.min(BASES, axis=0) - 0.21) - MAT_MARGIN  # 0.21: half a pedestal foot
    hi = np.maximum(table_hi[:2], np.max(BASES, axis=0) + 0.21) + MAT_MARGIN
    mat = box("FloorMat", (*(lo + hi) / 2, FLOOR_Z + 0.004), (*(hi - lo), 0.008), pbr("mat", (0.035, 0.04, 0.045), 0.9), bevel=0.004)
    joined([mat], "FloorMat")


if __name__ == "__main__":
    avatar.reset_scene()
    build()
    avatar.export("pour")
