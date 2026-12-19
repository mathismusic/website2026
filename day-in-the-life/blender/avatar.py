"""The primitive avatar: one standing rest skeleton, rigid body parts, and a
joint-position -> bone-rotation solver used to author every motion clip.

Coordinates are Blender's: Z-up, the character faces +Y, its left is -X.

A pose is specified in task space (the same form mocap joints would come in):
    hips:  position of the hips joint
    trunk: {bone: (direction, forward)} for hips/spine/chest/neck/head;
           omitted bones stand upright facing +Y
    limbs: {"leftArm"|"rightArm"|"leftLeg"|"rightLeg": (tip, tip_dir, pole)}
           tip = hand/toe tip position, tip_dir = hand/foot direction,
           pole = which way the elbow/knee bends
    grip:  {"left"|"right": g}, optional: 0 = open hand (default), 1 = fist
"""
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

from shapes import PALETTE, box, ellipsoid, finish, limb

FPS = 24
HAND_RADIUS = 0.03
UP, FWD = Vector((0, 0, 1)), Vector((0, 1, 0))

TRUNK = [("hips", 0.10), ("spine", 0.18), ("chest", 0.15), ("neck", 0.07), ("head", 0.28)]
UPPER_ARM, LOWER_ARM, HAND = 0.2349, 0.2579, 0.0907
UPPER_LEG, LOWER_LEG, FOOT = 0.4005, 0.4305, 0.1237
SHOULDER = Vector((0.19, 0, 0.13))  # from chest head, for the right side
HIP_JOINT = Vector((0.10, 0, 0))    # from hips head, for the right side
LIMBS = {
    "Arm": ("chest", "UpperArm", "LowerArm", "Hand", UPPER_ARM, LOWER_ARM, HAND),
    "Leg": ("hips", "UpperLeg", "LowerLeg", "Foot", UPPER_LEG, LOWER_LEG, FOOT),
}

STAND_HIPS_Z = 0.07 + LOWER_LEG + UPPER_LEG  # ankles 7 cm off the floor
ARM_HANG = Vector((0.17, 0, -1)).normalized()  # right arm, slight A-pose
FOOT_DIR = Vector((0, 0.12, -0.03)).normalized()
# Fingers (VRM 1.0 names): one fused four-finger group of two segments, and a two-segment thumb in front of
# the palm. Palm + finger segments = 0.091 ~ HAND, so the Hand bone (and every clip that uses it) is unchanged.
PALM, FINGER = 0.048, (0.023, 0.020)
THUMB, THUMB_BASE = (0.030, 0.025), (0.018, 0.020)  # thumb root: along the hand, then forward
CURL = {"IndexProximal": 80, "IndexIntermediate": 170, "ThumbMetacarpal": 40, "ThumbProximal": 50}  # deg at grip 1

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
        hang, w = side_vec(side, ARM_HANG), bones[f"{side}Hand"][0]
        k1 = w + PALM * hang
        k2 = k1 + FINGER[0] * hang
        bones[f"{side}IndexProximal"] = (k1, k2, f"{side}Hand")
        bones[f"{side}IndexIntermediate"] = (k2, k2 + FINGER[1] * hang, f"{side}IndexProximal")
        thumb = thumb_dir(side)
        t1 = w + THUMB_BASE[0] * hang + THUMB_BASE[1] * FWD
        t2 = t1 + THUMB[0] * thumb
        bones[f"{side}ThumbMetacarpal"] = (t1, t2, f"{side}Hand")
        bones[f"{side}ThumbProximal"] = (t2, t2 + THUMB[1] * thumb, f"{side}ThumbMetacarpal")
    return bones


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
            tip, tip_dir, pole = pose["limbs"][side + kind]
            root = roots[parent](side)
            end_joint = Vector(tip) - le * Vector(tip_dir).normalized()
            mid = two_bone_ik(root, end_joint, la, lb, pole)
            # Each segment takes the smallest extra swing from where its parent carried it.
            applied = delta[parent]
            for bone, direction in ((upper, mid - root), (lower, end_joint - mid), (end, Vector(tip_dir))):
                rest_d = (REST[side + bone][1] - REST[side + bone][0]).normalized()
                applied = (applied @ rest_d).rotation_difference(direction.normalized()) @ applied
                delta[side + bone] = applied

    # Fingers curl from the hand's orientation, in its rest frame: the fingers toward the palm (which faces
    # the thigh at rest), the thumb first turned about the hand's axis toward the palm, then bent toward it.
    for side in ("left", "right"):
        g = pose.get("grip", {}).get(side, 0.0)
        rot = lambda axis, bone: Quaternion(axis, math.radians(CURL[bone] * g))
        hand, hang, palm, thumb = delta[side + "Hand"], side_vec(side, ARM_HANG), side_vec(side, Vector((-1, 0, 0))), thumb_dir(side)
        curl, bend = hang.cross(palm).normalized(), thumb.cross(palm).normalized()
        oppose = bend.project(hang).normalized()  # the hand's axis, turning the thumb toward the palm
        delta[side + "IndexProximal"] = hand @ rot(curl, "IndexProximal")
        delta[side + "IndexIntermediate"] = hand @ rot(curl, "IndexIntermediate")
        delta[side + "ThumbMetacarpal"] = hand @ rot(oppose, "ThumbMetacarpal")
        delta[side + "ThumbProximal"] = delta[side + "ThumbMetacarpal"] @ rot(bend, "ThumbProximal")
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


def build_body(arm):
    at = lambda bone, off: tuple(REST[bone][0] + Vector(off))
    seg = lambda bone: (REST[bone][0], REST[bone][1])
    parts = [
        (ellipsoid("Pelvis", at("hips", (0, 0.02, 0.04)), (0.17, 0.14, 0.09), "pants"), "hips"),
        (ellipsoid("Torso", at("chest", (0, 0, -0.01)), (0.19, 0.12, 0.21), "shirt"), "chest"),
        (limb("Neck", *seg("neck"), 0.045, "skin"), "neck"),
        (ellipsoid("Head", at("head", (0, 0.01, 0.12)), (0.14, 0.14, 0.14), "skin"), "head"),
        (ellipsoid("Hair", at("head", (0, -0.02, 0.16)), (0.15, 0.15, 0.13), "hair"), "head"),
        (ellipsoid("EyeL", at("head", (-0.05, 0.136, 0.13)), (0.018, 0.008, 0.024), "eye"), "head"),
        (ellipsoid("EyeR", at("head", (0.05, 0.136, 0.13)), (0.018, 0.008, 0.024), "eye"), "head"),
    ]
    for side in ("left", "right"):
        s = side[0].upper()
        parts += [
            (limb(f"UpperArm{s}", *seg(f"{side}UpperArm"), 0.05, "shirt"), f"{side}UpperArm"),
            (limb(f"LowerArm{s}", *seg(f"{side}LowerArm"), 0.04, "skin"), f"{side}LowerArm"),
            (limb(f"Hand{s}", REST[f"{side}Hand"][0], REST[f"{side}IndexProximal"][0], HAND_RADIUS, "skin"), f"{side}Hand"),
            (limb(f"Fingers{s}A", *seg(f"{side}IndexProximal"), 0.026, "skin"), f"{side}IndexProximal"),
            (limb(f"Fingers{s}B", *seg(f"{side}IndexIntermediate"), 0.024, "skin"), f"{side}IndexIntermediate"),
            (limb(f"Thumb{s}A", *seg(f"{side}ThumbMetacarpal"), 0.013, "skin"), f"{side}ThumbMetacarpal"),
            (limb(f"Thumb{s}B", *seg(f"{side}ThumbProximal"), 0.012, "skin"), f"{side}ThumbProximal"),
            (limb(f"UpperLeg{s}", *seg(f"{side}UpperLeg"), 0.065, "pants"), f"{side}UpperLeg"),
            (limb(f"LowerLeg{s}", *seg(f"{side}LowerLeg"), 0.05, "pants"), f"{side}LowerLeg"),
            (limb(f"Foot{s}", *seg(f"{side}Foot"), 0.04, "shoe"), f"{side}Foot"),
        ]
    parts.append((headset(at), "head"))
    for obj, bone in parts:
        attach(obj, arm, bone)


def headset(at):
    """Quest 3-sized visor (184 x 98 x 75 mm, white shell, dark front) over the eyes, and a strap ring round
    the back of the head clear of the hair. One object; the page shows it only while teleoperating."""
    shell = box("HeadsetShell", at("head", (0, 0.17, 0.13)), (0.184, 0.075, 0.098), "headset")
    bevel = shell.modifiers.new("Bevel", "BEVEL")
    bevel.width, bevel.segments = 0.02, 3
    bpy.context.view_layer.objects.active = shell
    bpy.ops.object.modifier_apply(modifier="Bevel")
    front = box("HeadsetFront", at("head", (0, 0.2085, 0.13)), (0.15, 0.004, 0.07), "visor")
    bpy.ops.mesh.primitive_torus_add(major_radius=0.16, minor_radius=0.009, location=at("head", (0, -0.02, 0.13)))
    strap = finish(bpy.context.object, "HeadsetStrap", "visor")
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
    out = Path(__file__).resolve().parent.parent / "web" / "assets" / f"{name}.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
    )
