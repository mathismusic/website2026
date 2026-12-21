"""Render meshes from pinhole cameras given in OpenCV convention (x right, y down, z forward; x_cam = R X + t,
pixel = K x_cam), for the head fit: the landmark-correspondence renders of the base head and the verification
renders of the fitted head against the selfie frames.

Run:  blender -b --factory-startup -P blender/head_render.py -- <spec.json>

spec = {"out_dir": str, "cameras": [{"name", "K" (3x3), "R" (3x3), "t" (3), "size": [w, h]}],
        "meshes": [{"npz": path with verts (n,3), tris (m,3), optional uvs (m,3,2), "name", "texture": path | null,
                    "color": [r,g,b] (linear), "roughness", "metallic", "alpha": "OPAQUE"|"MASK"|"BLEND",
                    "alpha_value": float (BLEND without texture), "double_sided": bool}],
        "light": "even" | "studio", "transparent": bool, "samples": int}
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def material(spec):
    mat = bpy.data.materials.new(spec["name"])
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = spec.get("roughness", 0.5)
    bsdf.inputs["Metallic"].default_value = spec.get("metallic", 0.0)
    if spec.get("texture"):
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(spec["texture"])
        nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
        if spec.get("alpha") == "MASK":
            clip = nt.nodes.new("ShaderNodeMath")
            clip.operation = "GREATER_THAN"
            clip.inputs[1].default_value = 0.5
            nt.links.new(img.outputs["Alpha"], clip.inputs[0])
            nt.links.new(clip.outputs[0], bsdf.inputs["Alpha"])
    else:
        bsdf.inputs["Base Color"].default_value = (*spec.get("color", (0.5, 0.5, 0.5)), 1)
    if spec.get("alpha") == "BLEND":
        bsdf.inputs["Alpha"].default_value = spec.get("alpha_value", 0.2)
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = not spec.get("double_sided", False)
    return mat


def add_mesh(spec):
    d = np.load(spec["npz"])
    me = bpy.data.meshes.new(spec["name"])
    me.from_pydata(d["verts"].astype(float).tolist(), [], d["tris"].astype(int).tolist())
    if "uvs" in d.files:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", d["uvs"].astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), spec.get("smooth", True)))
    me.materials.append(material(spec))
    obj = bpy.data.objects.new(spec["name"], me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def lights(kind):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("w")
    sc.world = w
    bg = w.node_tree.nodes["Background"]
    if kind == "even":  # the office: bright, diffuse, from everywhere (a white room)
        bg.inputs[0].default_value = (1, 1, 1, 1)
        bg.inputs[1].default_value = 1.0
        rigs = [((0.0, 1.2, 2.4), 60, 1.5)]
    else:  # neutral studio: a soft key, a fill and a rim, plus grey ambient
        bg.inputs[0].default_value = (0.78, 0.80, 0.84, 1)
        bg.inputs[1].default_value = 0.6
        rigs = [((-1.2, 1.6, 2.3), 120, 1.2), ((1.4, 1.2, 1.8), 50, 1.5), ((0.0, -1.5, 2.2), 60, 1.0)]
    for loc, energy, size in rigs:
        light = bpy.data.lights.new("l", "AREA")
        light.energy, light.size = energy, size
        obj = bpy.data.objects.new("l", light)
        obj.location = loc
        sc.collection.objects.link(obj)
        obj.rotation_euler = (Vector((0, 0.1, 1.7)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def place_camera(cam, c):
    """OpenCV (K, R, t) -> Blender camera: Blender's camera axes are (x, -y, -z) of OpenCV's."""
    K, R, t = np.array(c["K"]), np.array(c["R"]), np.array(c["t"])
    w, h = c["size"]
    flip = np.diag([1.0, -1.0, -1.0])
    rot = (flip @ R).T                      # camera -> world, Blender axes
    loc = -R.T @ t
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, loc
    cam.matrix_world = Matrix(m.tolist())
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    assert abs(K[0, 2] - w / 2) < 1e-6 and abs(K[1, 2] - h / 2) < 1e-6 and abs(K[0, 0] - K[1, 1]) < 1e-6, \
        "principal point at the image centre and square pixels only"
    cam.data.lens = K[0, 0] * 36.0 / w      # sensor_fit HORIZONTAL: f_px = lens / sensor_width * width
    cam.data.clip_start, cam.data.clip_end = 0.01, 20
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = spec.get("samples", 32)
    sc.view_settings.view_transform = spec.get("view_transform", "Standard")
    sc.render.film_transparent = spec.get("transparent", False)
    sc.render.image_settings.color_mode = "RGBA" if spec.get("transparent") else "RGB"
    for m in spec["meshes"]:
        add_mesh(m)
    lights(spec.get("light", "even"))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    out = Path(spec["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for c in spec["cameras"]:
        place_camera(cam, c)
        sc.render.filepath = str(out / f"{c['name']}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
