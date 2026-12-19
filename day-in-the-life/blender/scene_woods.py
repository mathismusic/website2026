"""Scene: running a trail through the woods. Trees here (-> trees.glb); the trail,
streams, bridges and tree placement are laid out in web/woods.js along curves; the
run cycle is recorded onto the shared avatar by build_avatar.py.

Run:  blender -b --factory-startup -P blender/scene_woods.py   (tree models -> trees.glb)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
from mathutils import Quaternion, Vector

import avatar
from avatar import FWD, UP, turn
from shapes import PALETTE, finish

# ---- run cycle (in place, facing +Y) ----
RUN_FRAMES = 18     # one cycle = two steps = 0.75 s
CYCLE_DIST = 1.95   # metres the body travels per cycle; must match CYCLE_DIST in web/woods.js
STANCE = 0.27       # fraction of the cycle each foot is on the ground
LAND_Y = 0.30       # toe lands this far in front of the hips
TAKEOFF_Y = LAND_Y - CYCLE_DIST * STANCE  # planted foot sweeps back at exactly the running speed
HIP_Z, BOB = 0.79, 0.03
LIFT = 0.28         # peak toe height during swing
LEAN = 0.15         # forward trunk lean (rad)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def run_foot(phase, side):
    """Toe tip, foot direction, knee pole for one foot at its own cycle phase."""
    x = avatar.side_vec(side, Vector((0.09, 0, 0))).x
    if phase < STANCE:  # planted: slides back under the hips as the body moves forward
        return Vector((x, LAND_Y - CYCLE_DIST * phase, 0.04)), avatar.FOOT_DIR, Vector((0, 1, 0.2))
    s = (phase - STANCE) / (1 - STANCE)  # swing: lift, bring forward, set down
    tip = Vector((x, TAKEOFF_Y + (LAND_Y - TAKEOFF_Y) * smooth(s), 0.04 + LIFT * math.sin(math.pi * s)))
    return tip, turn(avatar.FOOT_DIR, -UP, 0.4 * math.sin(math.pi * s)), Vector((0, 1, 0.2))


def run_pose(t):
    """One running cycle, t in [0, 1]; the right foot lands at t=0, the left at t=0.5."""
    hips = Vector((0, 0, HIP_Z - BOB * math.cos(4 * math.pi * (t - STANCE / 2))))  # lowest at mid-stance
    twist = 0.08 * math.sin(2 * math.pi * t)  # pelvis turns with the legs, chest counter-turns
    yawed = lambda v, a: Quaternion(UP, a) @ Vector(v)
    pitched = lambda x, a: (turn(UP, FWD, x), yawed(turn(FWD, -UP, x), a))
    limbs = {"rightLeg": run_foot(t, "right"), "leftLeg": run_foot((t + 0.5) % 1, "left")}
    for side, phase in (("right", t), ("left", t + 0.5)):
        swing = math.cos(2 * math.pi * (phase - 0.5))  # +1 when this arm is fully forward (opposite leg lands)
        shoulder = hips + 0.10 * UP + 0.31 * turn(UP, FWD, LEAN) + avatar.side_vec(side, Vector((0.19, 0, 0)))
        tip = shoulder + avatar.side_vec(side, Vector((-0.03, 0, 0))) + Vector((0, 0.18 * swing, -0.30 + 0.08 * max(swing, 0)))
        limbs[side + "Arm"] = (tip, Vector((0, 0.6, 0.8)).normalized(),
                               avatar.side_vec(side, Vector((0.3, -1, -0.3))))  # elbows bent, pointing back
    return {"hips": hips,
            "trunk": {"hips": (UP, yawed(FWD, twist)), "spine": pitched(LEAN, 0), "chest": pitched(LEAN, -twist),
                      "neck": pitched(LEAN, -twist), "head": pitched(0.05, 0)},
            "limbs": limbs}


# ---- tree models ----
PALETTE.update({"bark": (0.42, 0.30, 0.22), "pine": (0.22, 0.42, 0.30), "leaf": (0.40, 0.60, 0.30),
                "leaf_light": (0.62, 0.74, 0.38), "birch": (0.90, 0.88, 0.82)})


def cone(name, center, radius, depth, mat, vertices=8):
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=radius, depth=depth, location=center)
    return finish(bpy.context.object, name, mat)


def trunk(name, height, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=radius, depth=height, location=(0, 0, height / 2))
    return finish(bpy.context.object, name, mat)


def blob(name, center, radius, mat, squash=1.0):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=radius, location=center)
    obj = bpy.context.object
    obj.scale.z = squash
    bpy.ops.object.transform_apply(scale=True)
    return finish(obj, name, mat)


def build_trees():
    """Variants at the origin, named <Variant>_<part>; the page scatters copies of each."""
    trunk("Pine_trunk", 1.0, 0.10, "bark")
    cone("Pine_low", (0, 0, 1.30), 0.90, 1.3, "pine")
    cone("Pine_mid", (0, 0, 1.95), 0.70, 1.1, "pine")
    cone("Pine_top", (0, 0, 2.50), 0.45, 0.9, "pine")

    trunk("Oak_trunk", 1.5, 0.13, "bark")
    blob("Oak_crown", (0, 0, 2.0), 0.95, "leaf")
    blob("Oak_side1", (0.5, 0.2, 1.7), 0.70, "leaf")
    blob("Oak_side2", (-0.45, -0.2, 1.8), 0.65, "leaf")

    trunk("Birch_trunk", 2.2, 0.07, "birch")
    blob("Birch_crown", (0, 0, 2.3), 0.60, "leaf_light")
    blob("Birch_side", (0.2, 0.1, 1.8), 0.45, "leaf_light")

    blob("Bush_body", (0, 0, 0.30), 0.45, "leaf", squash=0.7)


if __name__ == "__main__":
    avatar.reset_scene()
    build_trees()
    avatar.export("trees")
