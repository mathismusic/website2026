"""The avatar: Krishna at 1.83 m, a skinned MakeHuman-based mesh (avatar_source/, made by avatar_prep.py) bound to
one standing rest skeleton, and a joint-position -> bone-rotation solver used to author every motion clip.

Coordinates are Blender's: Z-up, the character faces +Y, its left is -X.

A pose is specified in task space (the same form mocap joints would come in):
    hips:  position of the hips joint
    trunk: {bone: (direction, forward)} for hips/spine/chest/neck/head;
           omitted bones stand upright facing +Y
    limbs: {"leftArm"|"rightArm"|"leftLeg"|"rightLeg": (tip, tip_dir, pole[, palm])}
           tip = hand/toe tip position, tip_dir = hand/foot direction,
           pole = which way the elbow/knee bends,
           palm = optional: which way the palm faces (else it keeps the smallest swing from rest, where it faces the
           thigh); the forearm takes half of that turn about its axis, the wrist the other half. For a leg, which
           way the foot's inner side faces (the shin turns half as far)
    grip:  {"left"|"right": g}, optional: 0 = open hand (default), 1 = fist; flexes every finger and the thumb
    fingers: {"left"|"right": {"Index"|"Middle"|"Ring"|"Little"|"Thumb": (a1, a2, a3[, spread])}}, optional: that
           digit's three joint angles (deg, each relative to the bone before; see FLEX) instead of the grip's, and
           a sideways spread first (deg about the palm's normal, at the knuckle / thumb root; hand_ik.py solves these)
"""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import head_apply
from shapes import PALETTE, box, finish

FPS = 24
UP, FWD = Vector((0, 0, 1)), Vector((0, 1, 0))
SOURCE = Path(__file__).resolve().parent.parent / "avatar_source"

# Bone lengths (m), measured by avatar_prep.py on the fitted body (it prints them): 1.83 m to the top of the scalp,
# MakeHuman's joint centres. build() checks the mesh's joints against REST, so these can't drift from the mesh.
TRUNK = [("hips", 0.0969), ("spine", 0.1369), ("chest", 0.3520), ("neck", 0.0952), ("head", 0.1605)]
UPPER_ARM, LOWER_ARM, HAND = 0.3051, 0.2874, 0.1904  # HAND: wrist to fingertip
UPPER_LEG, LOWER_LEG, FOOT = 0.4471, 0.4509, 0.2080  # FOOT: ankle to the toe tip, which is TOE_HEIGHT up
ANKLE, TOE_HEIGHT = 0.0904, 0.04  # standing: ankle joint and toe tip above the soles
SHOULDER = Vector((0.1903, 0.0239, 0.2463))  # from chest head, for the right side
HIP_JOINT = Vector((0.1126, 0, 0))           # from hips head, for the right side
MOUTH = Vector((0, 0.168, -0.035))           # the lips, from the head bone's head, in its rest frame
# Body depths for contacts, measured on the posed mesh (tests/test_avatar_glb.py checks the desk and blanket contacts):
SEAT_DEPTH = 0.086   # sitting with level thighs: hip joints above the seat (the back of the thighs rests on it)
PRONE_DEPTH = 0.157  # lying face down: hip joints above the ground (the front of the pelvis rests on it)
LIMBS = {
    "Arm": ("chest", "UpperArm", "LowerArm", "Hand", UPPER_ARM, LOWER_ARM, HAND),
    "Leg": ("hips", "UpperLeg", "LowerLeg", "Foot", UPPER_LEG, LOWER_LEG, FOOT),
}

STAND_HIPS_Z = ANKLE + LOWER_LEG + UPPER_LEG
ARM_HANG = Vector((0.17, 0, -1)).normalized()  # right arm, slight A-pose
FOOT_DIR = Vector((0, 0.12, -0.03)).normalized()  # 14 deg below horizontal: with the sole flat, the toe tip is
assert abs(ANKLE - FOOT * -FOOT_DIR.z - TOE_HEIGHT) < 1e-3  # TOE_HEIGHT above the ground
# Fingers (VRM 1.0 names): {side}{Index|Middle|Ring|Little}{Proximal|Intermediate|Distal} and
# {side}Thumb{Metacarpal|Proximal|Distal}, measured by avatar_prep.py. Right hand at rest (the left mirrors it): the
# knuckle (MCP) from the wrist, the finger's direction (straight at rest, in the hand's plane, a little spread), and its
# three phalanx lengths. The thumb runs from THUMB_ROOT along thumb_dir(). HAND (the clips' wrist-to-fingertip) is
# unchanged by the fingers.
FINGER_NAMES = ("Index", "Middle", "Ring", "Little")
SEGMENTS = ("Proximal", "Intermediate", "Distal")
FINGERS = {
    "Index": (Vector((0.0152, 0.0362, -0.1060)), Vector((0.1668, 0.0970, -0.9812)), (0.0276, 0.0248, 0.0281)),
    "Middle": (Vector((0.0208, 0.0088, -0.1065)), Vector((0.1676, -0.0203, -0.9857)), (0.0362, 0.0289, 0.0285)),
    "Ring": (Vector((0.0203, -0.0123, -0.1017)), Vector((0.1665, -0.1119, -0.9797)), (0.0318, 0.0263, 0.0282)),
    "Little": (Vector((0.0132, -0.0327, -0.0944)), Vector((0.1649, -0.1770, -0.9703)), (0.0225, 0.0166, 0.0210)),
}
THUMB_ROOT, THUMB = Vector((0.0041, 0.0290, -0.0379)), (0.0330, 0.0388, 0.0293)  # metacarpal, proximal, distal
# Grip g in [0, 1] flexes every finger by g * FLEX (deg at the MCP, PIP, DIP joints, each relative to the bone before)
# and the thumb by g * THUMB_FLEX (turned toward the palm about the hand's axis at its root, then bent at the next two).
FLEX, THUMB_FLEX = (80, 90, 60), (40, 50, 40)

PALETTE.update({"headset": (0.92, 0.92, 0.90), "visor": (0.08, 0.08, 0.09)})


def side_vec(side, v):
    """Mirror a right-side vector to the left side (-X)."""
    return Vector((-v.x, v.y, v.z)) if side == "left" else Vector(v)


def rest_bones():
    """Standing rest skeleton: {bone: (head, tail, parent)}."""
    bones, z = {}, STAND_HIPS_Z
    parent = None
    for name, length in TRUNK:
        bones[name] = (Vector((0, 0, z)), Vector((0, 0, z + length)), parent)
        parent, z = name, z + length
    chest_head = bones["chest"][0]
    for side in ("left", "right"):
        s = chest_head + side_vec(side, SHOULDER)
        hang = side_vec(side, ARM_HANG)
        e, w = s + UPPER_ARM * hang, s + (UPPER_ARM + LOWER_ARM) * hang
        bones[f"{side}UpperArm"] = (s, e, "chest")
        bones[f"{side}LowerArm"] = (e, w, f"{side}UpperArm")
        bones[f"{side}Hand"] = (w, w + HAND * hang, f"{side}LowerArm")
        h = bones["hips"][0] + side_vec(side, HIP_JOINT)
        k, a = h - UPPER_LEG * UP, h - (UPPER_LEG + LOWER_LEG) * UP
        bones[f"{side}UpperLeg"] = (h, k, "hips")
        bones[f"{side}LowerLeg"] = (k, a, f"{side}UpperLeg")
        bones[f"{side}Foot"] = (a, a + FOOT * FOOT_DIR, f"{side}LowerLeg")
    for side in ("left", "right"):  # fingers last, so the other bones keep their order
        w = bones[f"{side}Hand"][0]
        for finger, (root, direction, lengths) in FINGERS.items():
            head, d, parent = w + side_vec(side, root), side_vec(side, direction).normalized(), f"{side}Hand"
            for seg, length in zip(SEGMENTS, lengths):
                bones[f"{side}{finger}{seg}"] = (head, head + length * d, parent)
                head, parent = head + length * d, f"{side}{finger}{seg}"
        head, d, parent = w + side_vec(side, THUMB_ROOT), thumb_dir(side), f"{side}Hand"
        for seg, length in zip(("Metacarpal", "Proximal", "Distal"), THUMB):
            bones[f"{side}Thumb{seg}"] = (head, head + length * d, parent)
            head, parent = head + length * d, f"{side}Thumb{seg}"
    return bones


def thumb_axes(side):
    """The thumb's rest-frame axes: oppose (about the hand's axis, toward the palm) and bend (toward the palm)."""
    bend = thumb_dir(side).cross(side_vec(side, Vector((-1, 0, 0)))).normalized()
    return bend.project(side_vec(side, ARM_HANG)).normalized(), bend, bend


def hand_model(side):
    """One hand's geometry for hand_ik (numpy, rest frame): each digit's root (from the wrist), rest direction,
    phalanx lengths and flex axes, the palm's normal and the hand's axis."""
    palm = side_vec(side, Vector((-1, 0, 0)))
    model = {"palm": np.array(palm), "axis_rest": np.array(side_vec(side, ARM_HANG))}
    for finger, (root, direction, lengths) in FINGERS.items():
        d = side_vec(side, direction).normalized()
        model[finger] = {"root": np.array(side_vec(side, root)), "dir": np.array(d), "lengths": lengths,
                         "axis": np.array(d.cross(palm).normalized())}
    oppose, bend, _ = thumb_axes(side)
    model["Thumb"] = {"root": np.array(side_vec(side, THUMB_ROOT)), "dir": np.array(thumb_dir(side)), "lengths": THUMB,
                      "oppose": np.array(oppose), "bend": np.array(bend)}
    return model


def thumb_dir(side):
    return (side_vec(side, ARM_HANG) + 0.8 * FWD).normalized()


REST = rest_bones()


def two_bone_ik(root, target, len_a, len_b, pole):
    """Middle joint (elbow/knee) of a two-segment chain from root to target.

    Law of cosines gives how far along root->target the joint projects (x) and
    how far it sits off that line (h); `pole` picks which side it bends toward.
    """
    root, target, pole = Vector(root), Vector(target), Vector(pole)
    u = target - root
    d = u.length
    assert d < len_a + len_b, f"target out of reach: {d:.3f} >= {len_a + len_b:.3f}"
    u.normalize()
    x = (len_a**2 - len_b**2 + d**2) / (2 * d)
    h = math.sqrt(len_a**2 - x**2)
    v = (pole - pole.dot(u) * u).normalized()
    return root + x * u + h * v


def frame(direction, forward):
    """Orthonormal basis with Y along `direction` and Z toward `forward`."""
    y = Vector(direction).normalized()
    z = (Vector(forward) - Vector(forward).dot(y) * y).normalized()
    return Matrix((y.cross(z), y, z)).transposed()


def solve(pose):
    """Task-space pose -> ({bone: world rotation relative to rest}, hips position)."""
    hips = Vector(pose["hips"])
    delta, heads = {}, {}
    rest_frame = frame(UP, FWD)
    head = hips
    for name, length in TRUNK:
        d, f = pose.get("trunk", {}).get(name, (UP, FWD))
        delta[name] = (frame(d, f) @ rest_frame.inverted()).to_quaternion()
        heads[name] = head
        head = head + length * Vector(d).normalized()

    roots = {"chest": lambda s: heads["chest"] + delta["chest"] @ side_vec(s, SHOULDER),
             "hips": lambda s: heads["hips"] + delta["hips"] @ side_vec(s, HIP_JOINT)}
    for side in ("left", "right"):
        for kind, (parent, upper, lower, end, la, lb, le) in LIMBS.items():
            tip, tip_dir, pole, *palm = pose["limbs"][side + kind]
            root = roots[parent](side)
            end_joint = Vector(tip) - le * Vector(tip_dir).normalized()
            mid = two_bone_ik(root, end_joint, la, lb, pole)
            # Each segment takes the smallest extra swing from where its parent carried it.
            applied = delta[parent]
            for bone, direction in ((upper, mid - root), (lower, end_joint - mid), (end, Vector(tip_dir))):
                rest_d = (REST[side + bone][1] - REST[side + bone][0]).normalized()
                applied = (applied @ rest_d).rotation_difference(direction.normalized()) @ applied
                delta[side + bone] = applied
            if palm:  # turn the hand about its own axis until the palm faces `palm`; the forearm turns half as far
                d = Vector(tip_dir).normalized()
                flat = lambda v: (v - v.dot(d) * d).normalized()
                now, want = flat(delta[side + end] @ side_vec(side, Vector((-1, 0, 0)))), flat(Vector(palm[0]))
                angle = math.atan2(d.dot(now.cross(want)), now.dot(want))
                delta[side + lower] = Quaternion((end_joint - mid).normalized(), angle / 2) @ delta[side + lower]
                delta[side + end] = Quaternion(d, angle) @ delta[side + end]

    # Fingers flex from the hand's orientation, in its rest frame: each finger about its own axis (across the finger,
    # in the palm's plane), the thumb first turned about the hand's axis toward the palm, then bent toward it. A pose
    # may set a finger's three joint angles itself: fingers {side: {finger: (deg, deg, deg)}}; the rest follow grip.
    for side in ("left", "right"):
        g = pose.get("grip", {}).get(side, 0.0)
        own = pose.get("fingers", {}).get(side, {})
        hand, palm = delta[side + "Hand"], side_vec(side, Vector((-1, 0, 0)))
        for finger in (*FINGER_NAMES, "Thumb"):
            if finger == "Thumb":
                axes = thumb_axes(side)  # oppose, then bend twice
                segments, angles = ("Metacarpal", "Proximal", "Distal"), own.get(finger, [g * a for a in THUMB_FLEX])
            else:
                axis = side_vec(side, FINGERS[finger][1]).normalized().cross(palm).normalized()
                axes, segments, angles = (axis,) * 3, SEGMENTS, own.get(finger, [g * a for a in FLEX])
            q = hand @ Quaternion(palm, math.radians(angles[3])) if len(angles) > 3 else hand  # spread, then flex
            for seg, axis, a in zip(segments, axes, angles[:3]):
                q = q @ Quaternion(axis, math.radians(a))
                delta[side + finger + seg] = q
    return delta, hips


def apply_pose(arm, pose):
    """Set pose-bone rotations (and hips location) for a task-space pose.

    A bone's posed world orientation is D_parent . R . L with R its rest
    orientation, so for target world delta D: L = R^-1 . D_parent^-1 . D . R.
    """
    delta, hips = solve(pose)
    for pb in arm.pose.bones:
        r = pb.bone.matrix_local.to_3x3().to_quaternion()
        parent = delta[pb.parent.name] if pb.parent else Quaternion()
        pb.rotation_quaternion = r.inverted() @ parent.inverted() @ delta[pb.name] @ r
    root = arm.pose.bones["hips"]
    root.location = root.bone.matrix_local.to_3x3().inverted() @ (hips - REST["hips"][0])


def build_armature():
    arm = bpy.data.objects.new("Avatar", bpy.data.armatures.new("AvatarRig"))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (head, tail, _) in REST.items():
        eb = arm.data.edit_bones.new(name)
        eb.head, eb.tail = head, tail
    for name, (_, _, parent) in REST.items():
        if parent:
            arm.data.edit_bones[name].parent = arm.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def attach(obj, arm, bone):
    """Rigidly parent obj to a bone, keeping its current world placement."""
    world = obj.matrix_world.copy()
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    bpy.context.view_layer.update()
    obj.matrix_world = world


# Skinned parts in avatar_source/avatar_mesh.npz -> material: (texture, roughness, alpha mode, double-sided)
PARTS = {"Body": "Skin", "Head": "Skin", "Eyes": "Eyes", "Lashes": "Lashes",
         "Hair": "Hair", "Outfit": "Outfit", "Shoes": "Shoes"}
MATERIALS = {
    "Skin": ("skin.jpg", 0.55, "OPAQUE", False),  # the photo skin carries his brows and stubble
    "Eyes": ("eyes.png", 0.15, "MASK", False),
    "Lashes": ("lashes.png", 0.8, "MASK", True), "Hair": ("hair.png", 0.6, "MASK", True),
    "Outfit": ("outfit.jpg", 0.85, "OPAQUE", False), "Shoes": ("shoes.jpg", 0.7, "OPAQUE", False),
}
# Rest-pose bone heads that must sit on the mesh's own joints (MakeHuman joint names, right side; left mirrors).
JOINT_CHECK = {"UpperArm": "shoulder", "LowerArm": "elbow", "Hand": "hand", "UpperLeg": "upper-leg",
               "LowerLeg": "knee", "Foot": "ankle"}


def textured(name, texture, roughness, alpha, double_sided, normal_map=None):
    """Principled material on an image (the glTF exporter reads this node layout). MASK alpha is a 'greater than
    0.5' node, which the exporter turns into alphaMode MASK."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    img = nt.nodes.new("ShaderNodeTexImage")
    img.image = bpy.data.images.load(str(SOURCE / texture))
    nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if alpha == "MASK":
        clip = nt.nodes.new("ShaderNodeMath")
        clip.operation = "GREATER_THAN"
        clip.inputs[1].default_value = 0.5
        nt.links.new(img.outputs["Alpha"], clip.inputs[0])
        nt.links.new(clip.outputs[0], bsdf.inputs["Alpha"])
    if normal_map:
        nimg = nt.nodes.new("ShaderNodeTexImage")
        nimg.image = bpy.data.images.load(str(SOURCE / normal_map))
        nimg.image.colorspace_settings.name = "Non-Color"
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nimg.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    mat.use_backface_culling = not double_sided
    return mat


def plain(name, color, roughness, alpha=1.0):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Alpha"].default_value = alpha  # < 1: the exporter writes alphaMode BLEND
    if alpha < 1:
        mat.surface_render_method = "BLENDED"  # Blender's own renders (the default dithers)
    return mat


def mesh_object(name, verts, tris, uvs=None, material=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, dtype=float).tolist(), [], [list(map(int, f)) for f in tris])
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, dtype=np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    if material:
        me.materials.append(material)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def check_joints(data):
    """The skeleton constants above must match the joints of the mesh they deform (1 mm)."""
    for side, x in (("right", "r"), ("left", "l")):
        for bone, joint in JOINT_CHECK.items():
            err = (REST[side + bone][0] - Vector(data[f"joint_{x}-{joint}"])).length
            assert err < 1e-3, f"{side}{bone} head is {err * 1000:.1f} mm off the mesh's {x}-{joint} joint"
        for i, finger in enumerate(("Thumb", *FINGER_NAMES), 1):
            for j, seg in enumerate(("Metacarpal", "Proximal", "Distal") if finger == "Thumb" else SEGMENTS, 1):
                err = (REST[side + finger + seg][0] - Vector(data[f"joint_{x}-finger-{i}-{j}"])).length
                assert err < 1e-3, f"{side}{finger}{seg} head is {err * 1000:.1f} mm off the mesh's joint"
    for bone, joint in (("spine", "spine-4"), ("chest", "spine-2"), ("neck", "neck"), ("head", "head")):
        err = abs(REST[bone][0].z - data[f"joint_{joint}"][2])
        assert err < 1e-3, f"{bone} head is {err * 1000:.1f} mm off the mesh's {joint} joint height"


def build_body(arm):
    """The skinned parts (<= 4 bone weights per vertex, normalised by avatar_prep.py), and the glasses and headset
    rigidly on the head bone."""
    data = np.load(SOURCE / "avatar_mesh.npz")
    check_joints(data)
    bones = [str(b) for b in data["bones"]]
    materials = {name: textured(name, *spec, normal_map="outfit_normal.jpg" if name == "Outfit" else None)
                 for name, spec in MATERIALS.items()}
    for part, mat in PARTS.items():
        obj = mesh_object(part, data[f"{part}_verts"], data[f"{part}_tris"], data[f"{part}_uvs"], materials[mat])
        joints, weights = data[f"{part}_joints"], data[f"{part}_weights"]
        groups = {b: obj.vertex_groups.new(name=b) for b in bones}
        for v, (js, ws) in enumerate(zip(joints, weights)):
            for j, w in zip(js, ws):
                if w > 0:
                    groups[bones[j]].add([v], float(w), "REPLACE")
        obj.modifiers.new("Armature", "ARMATURE").object = arm
        obj.parent = arm
    mark = {k[5:]: Vector(data[k]) for k in data.files if k.startswith("mark_") and data[k].shape == (3,)}
    attach(head_apply.glasses_object(data, mesh_object, plain), arm, "head")
    attach(headset(mark, float(data["mark_hair_half_width"]), float(data["mark_hair_back"])), arm, "head")


def tube(points, radius, closed, sides=8):
    """Vertices and faces of a round tube swept along a polyline."""
    pts = [Vector(p) for p in points]
    n = len(pts)
    verts, faces = [], []
    for i, p in enumerate(pts):
        a, b = pts[(i - 1) % n] if closed or i > 0 else p, pts[(i + 1) % n] if closed or i < n - 1 else p
        t = (b - a).normalized()
        side = t.cross(UP if abs(t.z) < 0.9 else FWD).normalized()
        up = side.cross(t)
        verts += [p + radius * (math.cos(2 * math.pi * k / sides) * side + math.sin(2 * math.pi * k / sides) * up)
                  for k in range(sides)]
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        faces += [(i * sides + k, j * sides + k, j * sides + (k + 1) % sides, i * sides + (k + 1) % sides)
                  for k in range(sides)]
    return verts, faces


def headset(mark, hair_half_width, hair_back):
    """Quest 3-sized visor (184 x 98 x 75 mm, white shell, dark front) over the eyes, and a strap ring round the
    back of the head clear of the hair. One object; the page shows it only while teleoperating."""
    eyes = (mark["eye_l"] + mark["eye_r"]) / 2
    centre = eyes + Vector((0, 0.012 + 0.012 + 0.075 / 2, 0))  # back face 12 mm in front of the cornea
    shell = box("HeadsetShell", centre, (0.184, 0.075, 0.098), "headset")
    bevel = shell.modifiers.new("Bevel", "BEVEL")
    bevel.width, bevel.segments = 0.02, 3
    bpy.context.view_layer.objects.active = shell
    bpy.ops.object.modifier_apply(modifier="Bevel")
    front = box("HeadsetFront", centre + Vector((0, 0.0385, 0)), (0.15, 0.004, 0.07), "visor")
    back = hair_back - 0.008
    half_depth, half_width = (centre.y - back) / 2, max(hair_half_width + 0.008, 0.092)
    ring = [Vector((half_width * math.cos(a), (centre.y + back) / 2 + half_depth * math.sin(a), eyes.z + 0.01))
            for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    v, f = tube(ring, 0.009, closed=True, sides=10)
    strap = mesh_object("HeadsetStrap", v, f, material=bpy.data.materials["visor"])
    bpy.ops.object.select_all(action="DESELECT")
    for o in (shell, front, strap):
        o.select_set(True)
    bpy.context.view_layer.objects.active = shell
    bpy.ops.object.join()
    shell.name = "Headset"
    return shell


def build():
    arm = build_armature()
    build_body(arm)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm


def record_clip(arm, pose_fn, frames, name):
    """Key pose_fn(t), t in [0, 1], on every frame into a new action called `name`."""
    bpy.context.scene.render.fps = FPS
    arm.animation_data_create().action = None
    for f in range(frames + 1):
        apply_pose(arm, pose_fn(f / frames))
        for pb in arm.pose.bones:
            pb.keyframe_insert("rotation_quaternion", frame=f)
        arm.pose.bones["hips"].keyframe_insert("location", frame=f)
    action = arm.animation_data.action
    action.name = name
    action.use_fake_user = True  # keep it when the next clip replaces the active action
    return action


def turn(direction, axis_toward, angle):
    """Rotate `direction` by `angle` so it swings toward `axis_toward`."""
    d = Vector(direction).normalized()
    return Quaternion(d.cross(Vector(axis_toward)).normalized(), angle) @ d


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export(name):
    out = Path(__file__).resolve().parent.parent / "models" / f"{name}.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_vertex_color="ACTIVE",  # the baked contact shading (shapes.shade_contacts), where a scene has it
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
    )
