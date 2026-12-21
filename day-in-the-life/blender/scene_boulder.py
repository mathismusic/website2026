"""Scene: an outdoor boulder, climbed from the crash pad to standing on top.
Props here; the ascent is recorded onto the shared avatar by build_avatar.py.

Run:  blender -b --factory-startup -P blender/scene_boulder.py   (props -> boulder.glb)

The boulder's face is roughly the plane y = FACE_Y; the climber faces it (+Y).
Holds are placed by ray-casting onto the actual rock mesh, so IK targets lie
exactly on its surface whatever the noise does.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bmesh
import bpy
from mathutils import Vector, noise

import avatar
from avatar import FWD, UP, turn
from shapes import PALETTE, box, ellipsoid, finish

FACE_Y, TOP, DEPTH, WIDTH = 0.30, 2.75, 2.0, 3.2
PAD_TOP = 0.10
STAND = 0.975  # standing hips-to-ankle height as a fraction of leg length: legs straight but not locked

GRIP = Vector((0, -0.03, 0.02))                   # hand/toe tip: in front of and above a hold's centre
HAND_UP = Vector((0, 0.25, 1)).normalized()       # fingers up on face holds
HAND_FLAT = Vector((0, 1, -0.15)).normalized()    # palms on the top
POLE = {"leftArm": (-1, -0.3, -1), "rightArm": (1, -0.3, -1),  # elbows down and out: pulling
        "leftLeg": (-1, 0.3, 0), "rightLeg": (1, 0.3, 0.3)}     # knees out ("frog")
PUSH = {"leftArm": (-0.25, -1, 0.3), "rightArm": (0.25, -1, 0.3)}  # elbows back: pressing down
OVER = {"leftArm": (-1, -0.3, -0.3), "rightArm": (1, -0.3, -0.3)}  # elbows out: a hand sweeping up past the shoulder
HANG = {"leftArm": (-0.3, -1, 0), "rightArm": (0.3, -1, 0)}
KNEES_FWD = (0, 1, 0)
KNEE_UP_L, KNEE_UP_R = (-1, 0.4, 0.5), (0.3, 0.3, 1)  # high steps; each chosen so the knee neither flips nor hits the lip

FACE_HOLDS = {  # (x, z) on the face
    "A_L": (-0.25, 1.70), "A_R": (0.25, 1.60), "B_R": (0.30, 2.05), "C_L": (-0.22, 2.30),
    "D_R": (0.20, 2.62),
    "a_R": (0.20, 0.50), "a_L": (-0.24, 0.75), "b_R": (0.26, 1.10), "c_L": (-0.20, 1.35),
    "d_R": (0.22, 1.65), "e_L": (-0.24, 2.00), "f_R": (0.22, 2.30),
}
TOP_SPOTS = {  # (x, y) on the top
    "lip_L": (-0.22, FACE_Y + 0.12), "lip_R": (0.22, FACE_Y + 0.12),
    "rock_L": (-0.42, FACE_Y + 0.15), "stand_L": (-0.12, 0.62), "stand_R": (0.12, 0.62),
}

PALETTE.update({"rock": (0.62, 0.58, 0.52), "chalk": (0.93, 0.92, 0.88), "pad": (0.20, 0.30, 0.50)})


def build_rock():
    """Beveled box, subdivided and displaced along normals by Perlin noise (deterministic)."""
    sink = 0.2  # bury the bottom bevel below ground
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, FACE_Y + DEPTH / 2, (TOP - sink) / 2))
    rock = bpy.context.object
    rock.scale = (WIDTH, DEPTH, TOP + sink)
    bpy.ops.object.transform_apply(location=True, scale=True)  # object space == world space
    bevel = rock.modifiers.new("Bevel", "BEVEL")
    bevel.width, bevel.segments = 0.15, 3
    bpy.ops.object.modifier_apply(modifier="Bevel")
    bm = bmesh.new()
    bm.from_mesh(rock.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=4, use_grid_fill=True)
    bm.normal_update()
    for v in bm.verts:
        n = v.normal.copy()
        amp = 0.02 if n.z > 0.7 else 0.035 if n.y < -0.7 else 0.08  # flat-ish top and face, lumpy sides
        v.co += n * amp * noise.noise(v.co * 1.7)
    bm.to_mesh(rock.data)
    bm.free()
    return finish(rock, "Boulder", "rock")


def hit(rock, origin, direction):
    ok, location, _, _ = rock.ray_cast(Vector(origin), Vector(direction))
    assert ok, f"ray from {origin} missed the rock"
    return location


def route(rock):
    """Surface points of every hold and top spot, plus the top height at the standing spots."""
    points = {n: hit(rock, (x, -3, z), (0, 1, 0)) for n, (x, z) in FACE_HOLDS.items()}
    points.update({n: hit(rock, (x, y, 10), (0, 0, -1)) for n, (x, y) in TOP_SPOTS.items()})
    top_z = (points["stand_L"].z + points["stand_R"].z) / 2
    return points, top_z


# ---- motion: a contact schedule of stances ----
# A limb spec is ("fixed", tip, dir, pole) or ("hang",); "hang" follows the shoulder.

def face_hand(p, limb):
    return ("fixed", p + GRIP, HAND_UP, Vector(POLE[limb]))


def face_foot(p, limb):
    return ("fixed", p + GRIP, avatar.FOOT_DIR, Vector(POLE[limb]))


def top_hand(p, limb, pole):
    return ("fixed", p + Vector((0, 0, 0.03)), HAND_FLAT, Vector(pole[limb]))


def top_foot(p, pole):
    return ("fixed", p + Vector((0, 0, 0.04)), avatar.FOOT_DIR, Vector(pole))


def evaluate(spec, side, hips, lean):
    if spec[0] == "fixed":
        return spec[1], spec[2], spec[3]
    hang = avatar.side_vec(side, avatar.ARM_HANG)
    reach = 0.97 * (avatar.UPPER_ARM + avatar.LOWER_ARM + avatar.HAND)  # slightly bent, never fully straight
    return shoulder(hips, lean, side) + reach * hang, hang, Vector(HANG[side + "Arm"])


def shoulder(hips, lean, side):
    """Shoulder joint with the hips bone upright and spine/chest pitched forward by `lean`, as blend() poses them
    (the same chain avatar.solve builds)."""
    seg = dict(avatar.TRUNK)
    d, f = turn(UP, FWD, lean), turn(FWD, -UP, lean)
    pitch = (avatar.frame(d, f) @ avatar.frame(UP, FWD).inverted()).to_quaternion()
    return hips + seg["hips"] * UP + seg["spine"] * d + pitch @ avatar.side_vec(side, avatar.SHOULDER)


def stances(points, top_z):
    """[(frames, stance)]: the climb as a sequence of stances; frames = time to reach it."""
    P = points
    stand_hips = top_z + avatar.ANKLE + STAND * (avatar.UPPER_LEG + avatar.LOWER_LEG)  # toe tips TOE_HEIGHT up
    start = {"hips": Vector((0, -0.15, PAD_TOP + avatar.ANKLE + STAND * (avatar.UPPER_LEG + avatar.LOWER_LEG))),
             "lean": 0.0, "look": -0.2, "limbs": {
        "leftArm": ("hang",), "rightArm": ("hang",),
        "leftLeg": ("fixed", Vector((-avatar.HIP_JOINT.x, -0.03, PAD_TOP + avatar.TOE_HEIGHT)), avatar.FOOT_DIR, Vector(KNEES_FWD)),
        "rightLeg": ("fixed", Vector((avatar.HIP_JOINT.x, -0.03, PAD_TOP + avatar.TOE_HEIGHT)), avatar.FOOT_DIR, Vector(KNEES_FWD)),
    }}
    over_lip = Vector((0, -0.12, 0.25))  # moving limb rises before it goes forward over the lip
    # A hand goes over the lip mostly upward: the wrist trails a hand's length behind the fingertips, so a path that
    # also swung back would fold the arm onto the shoulder. The shoulders stay a set height under the lip (RISE: the
    # shoulders' height above the hips with the trunk upright).
    hand_over_lip = Vector((0, -0.05, 0.30))  # (and these two moves take 28 frames: the wrist travels ~0.9 m)
    RISE = dict(avatar.TRUNK)["hips"] + dict(avatar.TRUNK)["spine"] + avatar.SHOULDER.z
    high_step = P["f_R"].z + 0.2  # hips this far above the high foot hold: the knee up and out, not folded flat
    moves = [  # (frames, hips, lean, look, limb changes[, path bow])
        (24, (0, -0.08, 0.98), 0, -0.30, {"leftArm": face_hand(P["A_L"], "leftArm"),
                                          "rightArm": face_hand(P["A_R"], "rightArm")},
         Vector((0, 0.08, -0.05))),  # hands arc forward, not past the shoulders
        (16, (0.04, -0.04, 0.98), 0, -0.25, {"rightLeg": face_foot(P["a_R"], "rightLeg")}),
        (20, (0, -0.02, 1.00), 0, -0.25, {"leftLeg": face_foot(P["a_L"], "leftLeg")}),  # stand up on it next move
        # the climb proper: seven moves
        (20, (0.03, -0.02, 1.25), 0, -0.30, {"rightArm": face_hand(P["B_R"], "rightArm")}),
        (18, (0.05, -0.02, 1.38), 0, -0.20, {"rightLeg": face_foot(P["b_R"], "rightLeg")}),
        (20, (0.02, -0.02, 1.52), 0, -0.30, {"leftArm": face_hand(P["C_L"], "leftArm")}),
        (18, (-0.02, -0.02, 1.72), 0, -0.20, {"leftLeg": face_foot(P["c_L"], "leftLeg")}),
        (20, (0, -0.02, 1.82), 0, -0.30, {"rightArm": face_hand(P["D_R"], "rightArm")}),
        (18, (0.02, -0.02, 2.02), 0, -0.20, {"rightLeg": face_foot(P["d_R"], "rightLeg")}),
        (18, (-0.02, -0.02, 2.15), 0, -0.30, {"leftLeg": face_foot(P["e_L"], "leftLeg")}),
        # top-out
        (28, (-0.02, -0.02, top_z - RISE - 0.10), 0.05, -0.20, {"leftArm": top_hand(P["lip_L"], "leftArm", OVER)},
         hand_over_lip),
        (28, (0, -0.02, top_z - RISE - 0.06), 0.10, 0.00, {"rightArm": top_hand(P["lip_R"], "rightArm", OVER)},
         hand_over_lip),
        # knee up and out, away from the rock: the hips go over the lip while this foot is still below it
        (20, (0.02, 0.0, high_step), 0.20, 0.20, {"rightLeg": ("fixed", P["f_R"] + GRIP, avatar.FOOT_DIR, Vector((0.7, -0.3, 0.7)))}),
        (28, (0, 0.18, top_z + 0.13), 0.65, 0.30, {  # press: elbows flip from pulling to pushing
            "leftArm": top_hand(P["lip_L"], "leftArm", PUSH), "rightArm": top_hand(P["lip_R"], "rightArm", PUSH),
            "leftLeg": top_foot(P["rock_L"], KNEE_UP_L)}, over_lip),
        # Rock over the left foot and bring the feet under you, staying low: with hands
        # planted, a leaning trunk puts the shoulders ~0.35 m above the hips, so the
        # hips can't rise far above the top until the hands let go.
        (24, (-0.08, 0.30, top_z + 0.12), 0.75, 0.20, {}),
        (24, (-0.05, 0.33, top_z + 0.14), 0.85, 0.10, {"rightLeg": top_foot(P["stand_R"], KNEE_UP_R)}, over_lip),
        # Stand up with the feet still apart, letting go; then step the left foot in. (Stepping
        # it in while crouched swings the folded knee through a wide, fast arc.)
        (28, (-0.12, 0.45, top_z + 0.80), 0.0, -0.05, {
            "leftArm": ("hang",), "rightArm": ("hang",),
            "leftLeg": top_foot(P["rock_L"], KNEES_FWD), "rightLeg": top_foot(P["stand_R"], KNEES_FWD)},
         Vector((0, 0, 0.15))),
        (20, (0, 0.50, stand_hips), 0.0, -0.05, {"leftLeg": top_foot(P["stand_L"], KNEES_FWD)}, Vector((0, 0, 0.10))),
    ]
    out, current = [(0, start)], start
    for frames, hips, lean, look, changes, *bow in moves:
        current = {"hips": Vector(hips), "lean": lean, "look": look, "limbs": dict(current["limbs"], **changes),
                   "bow": bow[0] if bow else Vector((0, -0.08, 0.06))}
        out.append((frames, current))
    return out


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def blend(a, b, s):
    """Pose part-way (s in [0, 1]) from stance a to stance b. The hips lead; a moving
    limb leaves after a quarter of the move, on a path bowed by b["bow"] (away from the rock)."""
    h = smooth(s)
    hips = a["hips"].lerp(b["hips"], h)
    lean = a["lean"] + (b["lean"] - a["lean"]) * h
    look = a["look"] + (b["look"] - a["look"]) * h
    limbs = {}
    for limb, spec_a in a["limbs"].items():
        side = "left" if limb.startswith("left") else "right"
        tip_a, dir_a, pole_a = evaluate(spec_a, side, hips, lean)
        tip_b, dir_b, pole_b = evaluate(b["limbs"][limb], side, hips, lean)
        moving = (tip_a - tip_b).length > 1e-9
        letting_go = b["limbs"][limb][0] == "hang"  # hands lead, so the body never pulls away from them
        sl = smooth(s / 0.4) if letting_go else smooth((s - 0.25) / 0.75) if moving else h
        bow = b["bow"] * math.sin(math.pi * sl) if moving else Vector()
        limbs[limb] = (tip_a.lerp(tip_b, sl) + bow, dir_a.lerp(dir_b, sl).normalized(),
                       pole_a.lerp(pole_b, h).normalized())
    pitched = lambda x: (turn(UP, FWD, x), turn(FWD, -UP, x))
    trunk = {"spine": pitched(lean), "chest": pitched(lean), "neck": pitched(lean), "head": pitched(lean + look)}
    return {"hips": hips, "trunk": trunk, "limbs": limbs}


def ascent(points, top_z):
    """(pose_fn over t in [0, 1], total frames) for the whole climb."""
    seq = stances(points, top_z)
    total = sum(f for f, _ in seq)

    def pose(t):
        f = t * total
        for (_, a), (frames, b) in zip(seq, seq[1:]):
            if f <= frames:
                return blend(a, b, f / frames)
            f -= frames
        return blend(seq[-2][1], seq[-1][1], 1.0)

    return pose, total


def chalk(name, p, size):
    ellipsoid(name, p, size, "chalk")


def build_props():
    rock = build_rock()
    points, _ = route(rock)
    for n, p in points.items():
        if n in FACE_HOLDS:
            chalk(f"Hold_{n}", p, (0.06, 0.03, 0.045) if n[0].isupper() else (0.05, 0.03, 0.035))
        elif n.startswith("lip"):
            chalk(f"Chalk_{n}", p, (0.08, 0.06, 0.006))
    box("CrashPad", (0, FACE_Y - 0.70, PAD_TOP / 2), (2.4, 1.4, PAD_TOP), "pad")


if __name__ == "__main__":
    avatar.reset_scene()
    build_props()
    avatar.export("boulder")
