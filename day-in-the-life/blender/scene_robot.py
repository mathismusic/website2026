"""Robot cell: Franka Panda (orange, clear-coated) with ENPIRE (Fin Ray) fingers and a wrist D405,
two cubes, the task's table as a walnut butcher-block table, a steel pedestal and a floor mat. The
page poses each moving part from the recorded demo.

Run:  blender -b --factory-startup -P blender/scene_robot.py   (-> robot.glb)

Everything is in the robot base frame of FinrayCubeStack (Newton, Z-up, base at the origin); the
page raises it by BENCH_HEIGHT. Moving parts (links, fingers, cubes) sit at the origin with their
mesh in their own body frame, so a recorded body pose places them directly.
Geometry constants are copied from newton_finray_cube_stack / finray_cube_stack_env_cfg.py.
"""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

import avatar

MESHES = Path(__file__).resolve().parent.parent / "robot_source" / "meshes"
BENCH_HEIGHT = 0.615  # puts the table top (0.135 above the base) at 0.75 m; must match main.js
URDF_VISUAL_ROT = Matrix.Rotation(math.pi / 2, 4, "X")  # every Panda link's <visual> rpy = (pi/2, 0, 0)
S = math.sqrt(0.5)
ENPIRE_MOUNT = {  # finger STL frame in the finger-link frame: position, quaternion xyzw
    "panda_rightfinger": ((0.0014, -0.015199, 0.0693), (0.0, S, -S, 0.0)),
    "panda_leftfinger": ((-0.0014, 0.015199, 0.0693), (-S, 0.0, 0.0, S)),
}
TABLE_SIZE, TABLE_CENTER = (1.20, 1.0, 0.10), (0.91, 0.0, 0.085)
CUBE_EDGE = 0.040
D405_SIZE, D405_CENTER = (0.042, 0.042, 0.023), (0.060, 0.0, 0.0115)  # in the hand frame
FLOOR_Z = -BENCH_HEIGHT


def pbr(name, rgb, roughness, metallic=0.0, coat=0.0, glow=0.0):
    """Principled material (reused by name); colours are linear. Coat > 0 exports as KHR_materials_clearcoat;
    glow > 0 adds emission in the base colour (keeps a small object vivid in shadow)."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.04
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


orange = lambda: pbr("panda_orange", (0.85, 0.20, 0.02), 0.30, coat=1.0)  # glossy painted shells
dark = lambda: pbr("panda_dark", (0.02, 0.02, 0.022), 0.35, metallic=0.4)  # joint rings, flange, cable
steel = lambda: pbr("steel", (0.06, 0.06, 0.065), 0.35, metallic=0.7)
dark_wood = lambda: pbr("dark_wood", (0.06, 0.03, 0.015), 0.5)


def box(name, center, size, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width, mod.segments = bevel, 3
        bpy.ops.object.modifier_apply(modifier="Bevel")
        bpy.ops.object.shade_auto_smooth()
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def join_selected(name):
    parts = bpy.context.selected_objects
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = name
    return obj


def restyle(obj):
    """Repaint an imported Panda link: near-white shells -> orange, dark greys -> dark, small coloured
    accents (status LEDs, logos) kept. Faces are re-pointed at one slot per material, which also cuts
    the many per-part OBJ materials down to a few draw calls."""
    targets = []
    for slot in obj.material_slots:
        rgb = slot.material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value[:3]
        targets.append(orange() if min(rgb) > 0.8 else dark() if max(rgb) < 0.3 else slot.material)
    uniques = list(dict.fromkeys(targets))
    remap = np.array([uniques.index(m) for m in targets], dtype=np.int32)
    me = obj.data
    index = np.zeros(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", index)
    me.polygons.foreach_set("material_index", remap[index])
    me.materials.clear()
    for m in uniques:
        me.materials.append(m)


def panda_link(name, file):
    # No axis conversion: these OBJs are Y-up and the URDF's visual rotation turns them; Blender's
    # default OBJ conversion would rotate them a second time.
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.obj_import(filepath=str(MESHES / file), forward_axis="Y", up_axis="Z")
    obj = join_selected(name)
    obj.data.transform(URDF_VISUAL_ROT)
    restyle(obj)
    return obj


def enpire_finger(name, mat):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.stl_import(filepath=str(MESHES / "enpire_finger.stl"))  # metres, no axis conversion
    obj = join_selected(name)
    pos, (x, y, z, w) = ENPIRE_MOUNT[name]
    obj.data.transform(Matrix.Translation(pos) @ Quaternion((w, x, y, z)).to_matrix().to_4x4())
    bpy.ops.object.shade_auto_smooth()
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def build_robot():
    for i in range(8):
        panda_link(f"panda_link{i}", f"link{i}.obj")
    hand = panda_link("panda_hand", "hand.obj")
    d405 = box("D405", D405_CENTER, D405_SIZE, pbr("d405", (0.55, 0.56, 0.58), 0.4), bevel=0.003)
    bpy.ops.object.select_all(action="DESELECT")
    d405.select_set(True)
    hand.select_set(True)
    bpy.context.view_layer.objects.active = hand
    bpy.ops.object.join()  # the camera rides on the hand
    finger = pbr("enpire", (0.03, 0.03, 0.04), 0.55)
    enpire_finger("panda_leftfinger", finger)
    enpire_finger("panda_rightfinger", finger)


def value_noise(rng, cells, shape):
    """Smooth random field: a (cells_y+1, cells_x+1) grid of random values, linearly upsampled."""
    h, w = shape
    grid = rng.random((cells[1] + 1, cells[0] + 1))
    xs, ys = np.linspace(0, cells[0], w), np.linspace(0, cells[1], h)
    rows = np.array([np.interp(xs, np.arange(cells[0] + 1), r) for r in grid])
    return np.array([np.interp(ys, np.arange(cells[1] + 1), c) for c in rows.T]).T


def walnut_texture(path, w=1024, h=512, planks=5, seed=3):
    """Butcher-block walnut: `planks` boards along u, each with its own growth rings (dark latewood
    lines warped by noise), fine fibre streaks, and a dark seam between boards. Saved as a JPEG."""
    rng = np.random.default_rng(seed)
    v = np.linspace(0, 1, h)[:, None]
    board = np.minimum((v * planks).astype(int), planks - 1)
    offset, shade = rng.random(planks)[board], 0.85 + 0.3 * rng.random(planks)[board]
    warp = 0.6 * value_noise(rng, (3, 6), (h, w)) + 0.25 * value_noise(rng, (10, 24), (h, w))
    rings = (v * planks * 3.0 + offset * 7 + warp * 1.6) % 1.0
    tone = 0.45 + 0.55 * (1 - np.abs(np.sin(np.pi * rings)) ** 6)  # thin dark lines in light wood
    fibres = 0.88 + 0.12 * value_noise(rng, (90, 240), (h, w))
    seam = np.where(np.abs((v * planks + 0.5) % 1.0 - 0.5) > 0.494, 0.45, 1.0)
    t = np.clip(tone * fibres * shade * seam, 0, 1)[..., None]
    light, dark = np.array([0.66, 0.44, 0.26]), np.array([0.25, 0.13, 0.06])  # display (sRGB) colours
    rgb = dark + (light - dark) * t
    img = bpy.data.images.new("walnut", w, h)
    img.pixels.foreach_set(np.concatenate([rgb[::-1], np.ones((h, w, 1))], axis=2).astype(np.float32).ravel())
    img.filepath_raw, img.file_format = str(path), "JPEG"
    img.save()
    return img


def wood_material(img):
    mat = pbr("walnut", (1, 1, 1), 0.5, coat=0.12)  # oiled, a light satin lacquer
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    links.new(tex.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def top_uv(obj):
    """Planar UVs over the top's footprint (u along the table's length), so the boards run lengthwise;
    the sides get the same projection, which reads as end grain."""
    me = obj.data
    uv = me.uv_layers.active or me.uv_layers.new()
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    for loop in me.loops:
        co = me.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = ((co.x - min(xs)) / (max(xs) - min(xs)), (co.y - min(ys)) / (max(ys) - min(ys)))


def build_cell():
    for name, rgb in (("cube_red", (1.0, 0.03, 0.02)), ("cube_green", (0.05, 0.90, 0.10))):
        box(name, (0, 0, 0), (CUBE_EDGE,) * 3, pbr(name, rgb, 0.35, coat=0.3, glow=0.25), bevel=0.003)
    img = walnut_texture(Path(tempfile.gettempdir()) / "walnut.jpg")
    top = box("Table", TABLE_CENTER, TABLE_SIZE, wood_material(img), bevel=0.012)
    top_uv(top)

    # Dark walnut legs and apron under the top.
    under = TABLE_CENTER[2] - TABLE_SIZE[2] / 2
    leg_h = under - FLOOR_Z
    for i, (dx, dy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        x = TABLE_CENTER[0] + dx * (TABLE_SIZE[0] / 2 - 0.07)
        y = dy * (TABLE_SIZE[1] / 2 - 0.07)
        box(f"TableLeg{i}", (x, y, FLOOR_Z + leg_h / 2), (0.06, 0.06, leg_h), dark_wood(), bevel=0.006)
    for i, (sx, sy, cx, cy) in enumerate([(TABLE_SIZE[0] - 0.2, 0.025, 0, 1), (TABLE_SIZE[0] - 0.2, 0.025, 0, -1),
                                          (0.025, TABLE_SIZE[1] - 0.2, 1, 0), (0.025, TABLE_SIZE[1] - 0.2, -1, 0)]):
        x = TABLE_CENTER[0] + cx * (TABLE_SIZE[0] / 2 - 0.075)
        y = cy * (TABLE_SIZE[1] / 2 - 0.075)
        box(f"Apron{i}", (x, y, under - 0.05), (sx, sy, 0.09), dark_wood(), bevel=0.004)

    # The robot on a steel pedestal with base and top plates, all on a dark floor mat.
    box("Pedestal", (0.0, 0.0, FLOOR_Z / 2), (0.18, 0.18, BENCH_HEIGHT - 0.04), steel(), bevel=0.01)
    box("PedestalTop", (0.0, 0.0, -0.01), (0.26, 0.26, 0.02), steel(), bevel=0.004)
    box("PedestalFoot", (0.0, 0.0, FLOOR_Z + 0.015), (0.42, 0.42, 0.03), steel(), bevel=0.006)
    box("FloorMat", (0.65, 0.0, FLOOR_Z + 0.004), (2.5, 1.7, 0.008), pbr("mat", (0.035, 0.04, 0.045), 0.9), bevel=0.004)


if __name__ == "__main__":
    avatar.reset_scene()
    build_robot()
    build_cell()
    avatar.export("robot")
