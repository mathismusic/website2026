"""Two-arm cell: two KUKA iiwa7 arms (orange) with Allegro hands (dark, green touch-sensor tips) facing each other
across the task's table, a 20 cm stick they toss between them, and the goal (the same stick, translucent); both keep
the sim's per-face colours, so the stick's orientation and its match to the goal read. The page poses every body from
tools/export_twoarm_demo.py's replay.

Run:  blender -b --factory-startup -P blender/scene_twoarm.py   (-> twoarm.glb)

The meshes are the sim's own (robot_source/two_arm_ragger/scene_meshes.json, see its README section 5): each one is
already in its body's frame (the links collapse_fixed_joints merged into a body included), so every body is a node
at the origin, named as the replay names it ('arm0/iiwa7_link_7' -> 'arm0__iiwa7_link_7'), and a recorded body pose
places it directly. The table is replayed as a body too (constant pose): its "static" mesh, which is in the env
frame, is moved into the table's body frame. The env frame is Z-up with the arm bases on the ground (z = 0, the
page's floor; no bench). The sim's table floats (its underside is at z = 0.23), so legs and an apron are added under it
as in the pour cell, plus a floor mat in the robot cell's style; both are static, at the identity.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import bpy
import numpy as np

import avatar
from export_twoarm_demo import node_name
from scene_pour import decode, joined
from scene_robot import box, dark_wood, pbr, top_uv, walnut_texture, wood_material

SRC = Path(__file__).resolve().parent.parent / "robot_source" / "two_arm_ragger" / "scene_meshes.json"
SMOOTH_ANGLE = math.radians(30)  # edges sharper than this stay sharp; the rest is smooth-shaded
TABLE = "table_object/box"
TABLE_POS = np.array([0.0, 0.0, 0.38])  # its fixed pose (README section 4); its rotation is the identity
BASES = [(-1.1, 0.0), (1.1, 0.0)]  # arm0 and arm1 base (x, y), both on the ground at z = 0 (README section 4)
MAT_MARGIN = 0.38  # floor mat beyond the table and the arm bases, as in the robot cell
FACES = {(1.0, 0.0, 0.0): "red", (0.0, 1.0, 0.0): "green", (0.0, 0.0, 1.0): "blue",  # the stick's face colours
         (1.0, 1.0, 0.0): "yellow", (0.0, 1.0, 1.0): "cyan", (1.0, 1.0, 1.0): "white"}  # (cube_multicolor.mtl)
GOAL_ALPHA = 0.3
ARM_MATERIALS = {  # URDF colour (display values) -> material: name, roughness, metallic, clearcoat
    (1.0, 0.424, 0.039): ("kuka_orange", 0.30, 0.0, 1.0),  # links 1-6: glossy painted shells
    (0.4, 0.4, 0.4): ("kuka_grey", 0.45, 0.3, 0.0),  # base (link 0) and wrist (link 7) castings
    (0.6, 0.6, 0.6): ("allegro_mount", 0.35, 0.8, 0.0),  # the mount (no URDF colour; the sim's fallback grey): aluminium
    (0.2, 0.2, 0.2): ("allegro_dark", 0.40, 0.3, 0.0),  # palm and finger links
    (0.0, 0.5, 0.0): ("fingertip", 0.65, 0.0, 0.0),  # the touch-sensor fingertips: soft green
}


def linear(rgb):
    """The sim's colours are display (sRGB) values; Blender and glTF base colours are linear."""
    c = np.asarray(rgb, float)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def material(body, rgb):
    """Pick a body's material from its name and the entry's sim colour (one entry per URDF visual or face colour)."""
    if body == "object/object":  # one material per face colour, as in the sim (0 and 1 are the same in sRGB and linear)
        return pbr(f"stick_{FACES[tuple(rgb)]}", tuple(rgb), 0.35, coat=0.3, glow=0.25)
    if body == "goal_object/object":
        mat = pbr(f"goal_{FACES[tuple(rgb)]}", tuple(rgb), 0.35, glow=0.25)
        mat.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = GOAL_ALPHA
        return mat
    if body == TABLE:  # the sim's table has no material (drawn white): the other cells' walnut
        return wood_material(walnut_texture(Path(tempfile.gettempdir()) / "walnut.jpg"))
    name, roughness, metallic, coat = ARM_MATERIALS[tuple(round(c, 3) for c in rgb)]
    return pbr(name, linear(rgb), roughness, metallic=metallic, coat=coat)


def body_object(body, entries, q, origin=np.zeros(3)):
    """One object per body at the identity, its entries merged into one mesh with one slot per distinct material.
    origin is subtracted from the vertices (it moves the table's env-frame mesh into its body frame)."""
    verts, faces, mats, slots = [], [], [], []
    for entry in entries:
        p, i = decode(entry, q)
        faces.append(i + sum(len(v) for v in verts))
        verts.append(p - origin)
        mat = material(body, entry["color"])
        if mat not in mats:
            mats.append(mat)
        slots.append(np.full(len(i), mats.index(mat)))
    me = bpy.data.meshes.new(node_name(body))
    me.from_pydata(np.concatenate(verts).tolist(), [], np.concatenate(faces).tolist())
    for mat in mats:
        me.materials.append(mat)
    me.polygons.foreach_set("material_index", np.concatenate(slots).astype(np.int32))
    me.validate()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=SMOOTH_ANGLE)
    obj = bpy.data.objects.new(node_name(body), me)
    bpy.context.collection.objects.link(obj)
    return obj


def build():
    scene = json.loads(SRC.read_text())
    by_body = {}
    for entry in scene["meshes"]:
        by_body.setdefault(entry["body"], []).append(entry)
    by_body[TABLE] = by_body.pop("static")  # the npz's mesh_keys leave the table blank and draw it under "static"
    for body in scene["body_names"]:
        body_object(body, by_body[body], scene["mesh_q"], TABLE_POS if body == TABLE else np.zeros(3))
    top_uv(bpy.data.objects[node_name(TABLE)])  # the walnut boards run along the table's x
    table, _ = decode(by_body[TABLE][0], scene["mesh_q"])  # env frame
    base, _ = decode(by_body["arm0/iiwa7_base_link"][0], scene["mesh_q"])  # base frame, z up
    table_frame(table.min(0), table.max(0))
    floor_mat(table.min(0), table.max(0), np.linalg.norm(base[:, :2], axis=1).max())


def table_frame(table_lo, table_hi):
    """The pour cell's dark walnut legs and apron, from the table's underside (table_lo z) down to the floor (z = 0)."""
    (x0, y0, under), (x1, y1, _) = table_lo, table_hi
    cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    parts = [box(f"TableLeg{i}", (cx + dx * (sx / 2 - 0.07), cy + dy * (sy / 2 - 0.07), under / 2), (0.06, 0.06, under),
                 dark_wood(), bevel=0.006) for i, (dx, dy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)])]
    for i, (ax, ay, size) in enumerate([(0, 1, (sx - 0.2, 0.025)), (0, -1, (sx - 0.2, 0.025)),
                                        (1, 0, (0.025, sy - 0.2)), (-1, 0, (0.025, sy - 0.2))]):
        center = (cx + ax * (sx / 2 - 0.075), cy + ay * (sy / 2 - 0.075), under - 0.05)
        parts.append(box(f"Apron{i}", center, (*size, 0.09), dark_wood(), bevel=0.004))
    joined(parts, "TableFrame")


def floor_mat(table_lo, table_hi, base_radius):
    """The robot cell's floor mat, on the floor (z = 0), under the table and both arm bases (base_radius: the
    base's footprint radius about its vertical axis, so the bound holds whatever the base's yaw)."""
    lo = np.minimum(table_lo[:2], np.min(BASES, axis=0) - base_radius) - MAT_MARGIN
    hi = np.maximum(table_hi[:2], np.max(BASES, axis=0) + base_radius) + MAT_MARGIN
    mat = box("FloorMat", (*(lo + hi) / 2, 0.004), (*(hi - lo), 0.008), pbr("mat", (0.035, 0.04, 0.045), 0.9), bevel=0.004)
    joined([mat], "FloorMat")


if __name__ == "__main__":
    avatar.reset_scene()
    build()
    avatar.export("twoarm")
