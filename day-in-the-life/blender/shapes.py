"""Materials and mesh helpers shared by all scene scripts."""
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

PALETTE = {
    "skin": (0.96, 0.78, 0.64), "hair": (0.10, 0.08, 0.07), "eye": (0.05, 0.05, 0.05),
    "shirt": (0.32, 0.52, 0.72), "pants": (0.22, 0.24, 0.30), "shoe": (0.85, 0.85, 0.82),
}


def material(name):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*PALETTE[name], 1)
        bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def photo_material(name, roughness=0.8, bumps=True):
    """A material from a photographed surface, blender/textures/<name>.jpg, with its normal map <name>_n.jpg."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    nt, bsdf = mat.node_tree, mat.node_tree.nodes["Principled BSDF"]
    image = lambda file: bpy.data.images.load(str(Path(__file__).resolve().parent / "textures" / file))
    colour = nt.nodes.new("ShaderNodeTexImage")
    colour.image = image(f"{name}.jpg")
    nt.links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if bumps:
        normal, tangent = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
        normal.image = image(f"{name}_n.jpg")
        normal.image.colorspace_settings.name = "Non-Color"
        nt.links.new(normal.outputs["Color"], tangent.inputs["Color"])
        nt.links.new(tangent.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def lay_texture(obj, metres, turned=False):
    """UVs that lay a texture covering `metres` flat on each face, along the axis it faces; its u runs along x, or
    along y if `turned`."""
    uv = obj.data.uv_layers.active or obj.data.uv_layers.new(name="UVMap")
    for poly in obj.data.polygons:
        axis = max(range(3), key=lambda k: abs(poly.normal[k]))
        a, b = [k for k in range(3) if k != axis][:: -1 if turned else 1]
        for loop in poly.loop_indices:
            co = obj.data.vertices[obj.data.loops[loop].vertex_index].co
            uv.data[loop].uv = (co[a] / metres, co[b] / metres)
    return obj


def finish(obj, name, mat):
    obj.name = name
    obj.data.materials.append(mat if isinstance(mat, bpy.types.Material) else material(mat))
    return obj


def box(name, center, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return finish(obj, name, mat)


def cylinder(name, center, radius, depth, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius, depth=depth, location=center)
    bpy.ops.object.shade_smooth()
    return finish(bpy.context.object, name, mat)


def ellipsoid(name, center, radii, mat, rotation=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1, location=center)
    obj = bpy.context.object
    obj.scale = radii
    if rotation is not None:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rotation
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.shade_smooth()
    return finish(obj, name, mat)


def capsule(name, a, b, radius, mat):
    """Capsule around segment a->b: a UV sphere whose halves are pushed apart along the axis. The ring
    count is odd so no ring sits on the equator (it would stay put and pinch the middle)."""
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=13, radius=radius)
    obj = bpy.context.object
    half = (b - a).length / 2
    for v in obj.data.vertices:
        v.co.z += half if v.co.z > 0 else -half
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (b - a).normalized().to_track_quat("Z", "Y")
    obj.location = (a + b) / 2
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.shade_smooth()
    return finish(obj, name, mat)


def limb(name, a, b, radius, mat):
    """Ellipsoid spanning segment a->b, slightly overlong so joints don't gap."""
    a, b = Vector(a), Vector(b)
    d = b - a
    rot = d.normalized().to_track_quat("Z", "Y")
    return ellipsoid(name, (a + b) / 2, (radius, radius, d.length / 2 + radius * 0.6), mat, rot)


def soft_box(name, center, size, mat, radius=0.01, segments=3):
    """A box with rounded edges, shaded smooth."""
    obj = box(name, center, size, mat)
    bevel = obj.modifiers.new("Round", "BEVEL")
    bevel.width, bevel.segments = min(radius, 0.49 * min(size)), segments
    return smooth_and_apply(obj)


def slab(name, center, size, mat, radius=0.01, step=0.1):
    """A soft_box whose top is divided every `step` m, fine enough to carry shade_contacts' shading."""
    obj = soft_box(name, center, size, mat, radius)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for k in range(2):
        half = size[k] / 2 - radius
        n = max(1, round(2 * half / step))
        for i in range(1, n):
            at = Vector((0, 0, 0))
            at[k] = -half + 2 * half * i / n
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=at,
                                   plane_no=Vector((k == 0, k == 1, 0)))
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def lathe(name, center, profile, mat, sides=40):
    """The surface swept by turning `profile`, a list of (radius, height), about the vertical through `center`."""
    verts = [(r * math.cos(a), r * math.sin(a), z) for r, z in profile
             for a in (2 * math.pi * i / sides for i in range(sides))]
    faces = [(j * sides + i, j * sides + (i + 1) % sides, (j + 1) * sides + (i + 1) % sides, (j + 1) * sides + i)
             for j in range(len(profile) - 1) for i in range(sides)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, me)
    obj.location = center
    bpy.context.scene.collection.objects.link(obj)
    select(obj)
    bpy.ops.object.shade_smooth()
    return finish(obj, name, mat)


def mug(name, center, mat, coffee, handle):
    """A stoneware mug, 9 cm tall and 8 cm across, of coffee; its handle points along `handle` (degrees from +x)."""
    r, h, wall = 0.04, 0.045, 0.004
    body = lathe(name, center, [(0.001, -h), (r - 0.007, -h), (r - 0.002, -h + 0.003), (r, -h + 0.009), (r, h - 0.002),
                                (r - 0.001, h), (r - wall + 0.001, h), (r - wall, h - 0.002), (r - wall, -h + 0.01),
                                (0.001, -h + 0.006)], mat)
    a = math.radians(handle)
    arc = [(r - 0.003, 0.028), (r + 0.018, 0.026), (r + 0.026, 0.004), (r + 0.016, -0.020), (r - 0.003, -0.026)]
    grip = tube(f"{name}Handle", [Vector(center) + Vector((d * math.cos(a), d * math.sin(a), z)) for d, z in arc], 0.005, mat)
    drink = cylinder("Coffee", Vector(center) + Vector((0, 0, 0.032)), r - wall, 0.002, coffee)
    for part in (grip, drink):
        part.parent = body
        part.matrix_parent_inverse = Matrix.Translation(-Vector(center))
    return body


def cushion(name, center, size, mat, puff=0.25):
    """An upholstered pad: a box whose faces bulge and whose edges are round."""
    obj = box(name, center, size, mat)
    for v in obj.data.vertices:
        v.co = (v.co.x * (1 + puff / 4), v.co.y * (1 + puff / 4), v.co.z)
    crease = obj.modifiers.new("Round", "BEVEL")
    crease.width, crease.segments = 0.22 * min(size), 2
    obj.modifiers.new("Puff", "SUBSURF").levels = 2
    return smooth_and_apply(obj)


def tube(name, points, radius, mat, closed=False, sides=6):
    """A round tube through `points`, bending smoothly at them."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution, curve.resolution_u = "3D", radius, sides // 2, 6
    curve.use_fill_caps = not closed
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    spline.use_cyclic_u = closed
    for p, co in zip(spline.bezier_points, points):
        p.co, p.handle_left_type, p.handle_right_type = co, "AUTO", "AUTO"
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    select(obj)
    bpy.ops.object.convert(target="MESH")
    return finish(smooth_and_apply(bpy.context.object), name, mat)


def select(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def smooth_and_apply(obj):
    select(obj)
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.ops.object.shade_smooth()
    return obj


def shade_contacts(distance=0.35, strength=0.85, skip=()):
    """Bakes ambient occlusion (how much of the sky each vertex sees within `distance` m) into the meshes' vertex
    colours, which darken corners and contacts. The web page has no other shading at that scale."""
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.samples, scene.cycles.device = "CYCLES", 64, "CPU"
    scene.world = scene.world or bpy.data.worlds.new("World")
    scene.world.light_settings.distance = distance
    for obj in [o for o in scene.objects if o.type == "MESH" and o.name not in skip]:
        if obj.data.users > 1:
            continue
        layer = obj.data.color_attributes.new("AO", "BYTE_COLOR", "POINT")
        obj.data.color_attributes.active_color = layer
        obj.data.color_attributes.render_color_index = obj.data.color_attributes.active_color_index
        select(obj)
        bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
        for c in obj.data.color_attributes["AO"].data:
            v = 1 - strength * (1 - c.color[0])
            c.color = (v, v, v, 1)
