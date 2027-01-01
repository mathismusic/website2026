"""The run cycle for the trail through the woods, recorded onto the shared avatar by build_avatar.py. The woods themselves
are laid out in web/woods.js, from the models tools/nature/ builds.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

from mathutils import Quaternion, Vector

import avatar
from avatar import FWD, UP, turn

# ---- run cycle (in place, facing +Y): a 6:00 mile ----
# The page plays the clip by distance (phase = distance / CYCLE_DIST), so the feet never slide; it is authored at its
# design speed, 4.47 m/s, so its cadence, flight time and bob are right when the runner moves at that speed.
RUN_FRAMES = 16     # one cycle = two steps = 16 frames at 24 fps = 0.667 s: 180 steps a minute
CYCLE_DIST = 2.98   # metres the body travels per cycle (4.47 m/s); must match CYCLE_DIST in web/woods.js
CYCLE_TIME = RUN_FRAMES / avatar.FPS
STANCE = 0.28       # fraction of the cycle each foot is on the ground (0.19 s); the rest of each step is flight
G = 9.81
FLIGHT = (0.5 - STANCE) * CYCLE_TIME          # s with both feet off the ground, each step
V_LAND = G * FLIGHT / 2                       # vertical speed at landing and takeoff, free fall in between
DIP = V_LAND * STANCE * CYCLE_TIME / math.pi  # the hips sink this far below landing height by mid-stance (half sine)
LEG = avatar.UPPER_LEG + avatar.LOWER_LEG
HIP_Z = avatar.ANKLE + 0.95 * LEG  # hips height at landing and takeoff: the landing leg nearly straight
LAND_Y = 0.52 * LEG  # the toe lands this far in front of the hips and stays put, so it leaves STANCE * CYCLE_DIST further back
FOOT_X = 0.07       # feet land close to the midline
# Foot bone below horizontal: forefoot landing, flat (the sole on the ground: the foot's rest pitch), toes.
PITCH_FLAT = math.atan2(-avatar.FOOT_DIR.z, avatar.FOOT_DIR.y)
PITCH_LAND, PITCH_OFF = PITCH_FLAT + math.radians(14), math.radians(75)
LEG_POLE = Vector((0, 1, 0.2))  # knees bend forward
# Swing, in joint angles from straight down (side view, forward positive) at points in the cycle: the heel comes up
# behind toward the glute, then the knee drives forward and up and the shin unfolds to reach for the ground.
# Keys are (phase, angle, rate per unit phase); the stance supplies the first and last.
SWING_KEYS = {
    "thigh": [(0.85, math.radians(62), 0)],         # most knee drive
    "knee": [(0.55, math.radians(125), 0),          # most knee bend: heel recovery
             (0.85, math.radians(75), -8.0)],       # still folded at the drive (shin about vertical), then unfolding
    "ankle": [(0.62, math.radians(80), 0)],         # foot back near neutral (76 deg from the shin standing)
}
# Rates (thigh, knee, ankle) the swing leaves the ground and lands with: the leg still swinging back after toe-off,
# and the thigh sweeping back as the foot lands, so the foot meets the ground already moving back like the ground.
OFF_RATES, LAND_RATES = (-4.0, -4.0, -4.0), (-6.0, 0.0, 0.0)
PELVIS_YAW, CHEST_YAW = 0.12, 0.10      # rad: the pelvis turns with the legs, the chest against it
LEAN = 0.14         # forward trunk lean (rad, 8 deg)
# Arms, in a plane through each shoulder turned TOE_IN toward the midline and tilted ARM_OUT outward at the bottom (so
# the fists pass just outside the hips): upper arm ARM_MID +- ARM_SWING from straight down, elbow ELBOW +- ELBOW_SWING
# (more bent in front), hands in loose fists in line with the forearm.
ARM_MID, ARM_SWING = math.radians(-8), math.radians(32)
ELBOW, ELBOW_SWING = math.radians(90), math.radians(8)
TOE_IN, ARM_OUT = math.radians(10), math.radians(11)
FIST = 0.9          # grip: 0 = open hand, 1 = the teleop's clenched fist; 0.9 = fingers ~72/81 deg, loose
SEG = dict(avatar.TRUNK)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def hermite(x, keys):
    """Piecewise cubic through keys [(x, value, slope)] (x ascending): passes each value with that slope."""
    for (x0, v0, m0), (x1, v1, m1) in zip(keys, keys[1:]):
        if x <= x1:
            h = x1 - x0
            u = (x - x0) / h
            return ((2 * u**3 - 3 * u**2 + 1) * v0 + (u**3 - 2 * u**2 + u) * h * m0
                    + (3 * u**2 - 2 * u**3) * v1 + (u**3 - u**2) * h * m1)
    raise ValueError(x)


def along(angle):
    """Unit vector at `angle` from straight down, in the side view (forward positive)."""
    return Vector((0, math.sin(angle), -math.cos(angle)))


def down_angle(v):
    return math.atan2(v.y, -v.z)


def hip_height(t):
    """Once per step: a half sine down and up through stance (lowest at mid-stance), then a free-fall arc."""
    s = (t % 0.5) * CYCLE_TIME  # seconds since the last landing
    if s < STANCE * CYCLE_TIME:
        return HIP_Z - DIP * math.sin(math.pi * s / (STANCE * CYCLE_TIME))
    s -= STANCE * CYCLE_TIME
    return HIP_Z + V_LAND * s - G * s * s / 2


def hip_joint(phase, side):
    """A hip joint at its own leg's phase (the right leg's phase is the cycle's t): the pelvis turns with the legs,
    each hip furthest forward as its foot lands."""
    yaw = PELVIS_YAW * math.cos(2 * math.pi * phase)
    return Vector((0, 0, hip_height(phase))) + Quaternion(UP, yaw) @ avatar.side_vec(side, avatar.HIP_JOINT)


def stance_foot(phase, side):
    """Planted foot, phase in [0, STANCE]: the toe tip stays put (sliding back under the hips at exactly the running
    speed) while the heel drops after landing on the forefoot and rises again to push off."""
    s = phase / STANCE
    pitch = PITCH_LAND + (PITCH_FLAT - PITCH_LAND) * smooth(s / 0.4) + (PITCH_OFF - PITCH_FLAT) * smooth((s - 0.5) / 0.5)
    tip = avatar.side_vec(side, Vector((FOOT_X, LAND_Y - CYCLE_DIST * phase, avatar.TOE_HEIGHT)))
    return tip, Vector((0, math.cos(pitch), -math.sin(pitch)))


def stance_angles(phase):
    """(thigh, knee bend, ankle) of the planted right leg, from the same IK the solver uses."""
    hip = hip_joint(phase, "right")
    tip, foot = stance_foot(phase, "right")
    ankle = tip - avatar.FOOT * foot
    knee = avatar.two_bone_ik(hip, ankle, avatar.UPPER_LEG, avatar.LOWER_LEG, LEG_POLE)
    thigh, shin = down_angle(knee - hip), down_angle(ankle - knee)
    return thigh, thigh - shin, down_angle(foot) - shin


def swing_keys():
    """Hermite keys for each swing angle (thigh, knee, ankle): from the stance's angles at toe-off, through
    SWING_KEYS, to the stance's angles at landing, leaving and arriving at OFF_RATES and LAND_RATES."""
    off, land = stance_angles(STANCE), stance_angles(0)
    return [[(STANCE, a, ra), *SWING_KEYS[name], (1, b, rb)]
            for name, a, b, ra, rb in zip(("thigh", "knee", "ankle"), off, land, OFF_RATES, LAND_RATES)]


SWING = swing_keys()


def run_leg(phase, side):
    """(toe tip, foot direction, knee pole) of one leg at its own phase: right foot lands at 0."""
    if phase < STANCE:
        return (*stance_foot(phase, side), LEG_POLE)
    thigh, knee, ankle = (hermite(phase, keys) for keys in SWING)
    shin = thigh - knee
    hip = hip_joint(phase, side)
    tip = hip + avatar.UPPER_LEG * along(thigh) + avatar.LOWER_LEG * along(shin) + avatar.FOOT * along(shin + ankle)
    tip.x = avatar.side_vec(side, Vector((FOOT_X, 0, 0))).x
    return tip, along(shin + ankle), LEG_POLE


def shoulder(hips, trunk, side):
    """Shoulder position for this hips position and trunk (the same chain avatar.solve builds)."""
    chest = hips + SEG["hips"] * UP + SEG["spine"] * trunk["spine"][0]
    turn_ = (avatar.frame(*trunk["chest"]) @ avatar.frame(UP, FWD).inverted()).to_quaternion()
    return chest + turn_ @ avatar.side_vec(side, avatar.SHOULDER)


def run_arm(shoulder_pos, phase, side):
    """(hand tip, hand direction, elbow pole) at the opposite leg's phase: fully forward as that foot lands."""
    swing = math.cos(2 * math.pi * phase)
    upper, elbow = ARM_MID + ARM_SWING * swing, ELBOW + ELBOW_SWING * swing
    fwd = avatar.side_vec(side, Vector((-math.sin(TOE_IN), math.cos(TOE_IN), 0)))  # the arm's plane: forward ...
    down = avatar.side_vec(side, Vector((math.sin(ARM_OUT), 0, -math.cos(ARM_OUT))))  # ... and down
    down = (down - down.dot(fwd) * fwd).normalized()
    to = lambda a: math.sin(a) * fwd + math.cos(a) * down
    elbow_pos = shoulder_pos + avatar.UPPER_ARM * to(upper)
    hand = to(upper + elbow)
    return elbow_pos + avatar.LOWER_ARM * hand + avatar.HAND * hand, hand, elbow_pos - shoulder_pos


def run_pose(t):
    """One running cycle, t in [0, 1]; the right foot lands at t=0, the left at t=0.5."""
    hips = Vector((0, 0, hip_height(t)))
    twist = PELVIS_YAW * math.cos(2 * math.pi * t)  # right hip forward as the right foot lands
    chest_yaw = -CHEST_YAW * math.cos(2 * math.pi * t)  # right shoulder forward with the right arm
    yawed = lambda a: Quaternion(UP, a) @ FWD
    lean = turn(UP, FWD, LEAN)
    trunk = {"hips": (UP, yawed(twist)), "spine": (lean, FWD), "chest": (lean, yawed(chest_yaw)),
             "neck": (lean, yawed(chest_yaw)), "head": (turn(UP, FWD, 0.05), FWD)}  # head steady, looking ahead
    limbs = {"rightLeg": run_leg(t % 1, "right"), "leftLeg": run_leg((t + 0.5) % 1, "left")}
    for side, opposite_leg in (("right", t + 0.5), ("left", t)):
        limbs[side + "Arm"] = run_arm(shoulder(hips, trunk, side), opposite_leg, side)
    return {"hips": hips, "trunk": trunk, "limbs": limbs, "grip": {"left": FIST, "right": FIST}}
