"""Materials and primitive-mesh helpers shared by all scene scripts."""
import bpy
from mathutils import Vector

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
