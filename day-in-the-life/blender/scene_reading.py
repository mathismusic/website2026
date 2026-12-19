"""Scene: reading on a blanket by the pond, lying on the stomach; turns a page, sips coffee.
Props and their animation here (-> reading.glb); the reader's motion is recorded onto the shared
avatar by build_avatar.py from the same pose function, so both clips are READING_FRAMES long and
the page plays them together.

Run:  blender -b --factory-startup -P blender/scene_reading.py   (props -> reading.glb)

Scene-local, Blender coords: the reader lies along +Y (head toward +Y), belly down, so the
reader's right side is +X.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
from mathutils import Matrix, Vector

import avatar
from shapes import PALETTE, box, cylinder

READING_FRAMES = 240  # 10 s loop
BLANKET_TOP = 0.01
# Prone, the pelvis's 0.14 m front-back radius is vertical, so this rests it on the blanket.
HIPS = Vector((0, 0, 0.165))
TRUNK_PITCH = {"hips": 0, "spine": 15, "chest": 25, "neck": 45}  # degrees above horizontal
HEAD_READ, HEAD_SIP = 25, 45  # head pitch: looking down at the book / tipped back to sip

BOOK = Vector((0, 0.68, 0))  # spine of the open book, on the blanket
PAGE_W, PAGE_D = 0.145, 0.205
HINGE = BOOK + Vector((0, 0, 0.036))  # the turning page lies on top of the right half
RELEASE = math.radians(-110)  # the hand lets go here; the page falls flat on its own

# Right hand resting on the book's side edge (left mirrored), far enough forward that the forearm
# lies flat and the elbow can rest on the blanket (hands any closer fold the arm and lift the elbow).
REST_TIP = Vector((0.13, 0.66, 0.066))
REST_DIR = Vector((0, 1, -0.1)).normalized()
PINCH_DIR = Vector((-0.6, 0, -0.8))     # fingers down onto the page's outer edge
ARM_POLE = Vector((0.4, -0.3, -1))      # elbows out and down onto the blanket
MUG_REST = Vector((0.27, 0.62, BLANKET_TOP + 0.045))  # mug centre
GRIP_DIR = Vector((-1, 1, 0)).normalized()  # fingers wrap the mug from its back-right
GRIP = 0.05 * GRIP_DIR                       # mug centre relative to the hand tip while held
MUG_TILT = math.radians(35)                  # rim toward the face while sipping
TOE = Vector((0.12, -0.85, 0.03))
FOOT_DOWN = Vector((0, -0.35, -0.94)).normalized()  # toes pointed, resting on the blanket
KNEE_POLE = Vector((0, 0, -1))

PALETTE.update({"blanket": (0.80, 0.40, 0.33), "cover": (0.45, 0.20, 0.18), "paper": (0.96, 0.94, 0.86),
                "mug": (0.95, 0.93, 0.85), "coffee": (0.30, 0.18, 0.10)})


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return smooth((t - a) / (b - a))


def prone(deg):
    """(direction, forward) for a trunk bone pitched `deg` above horizontal; forward is the belly side."""
    a = math.radians(deg)
    return Vector((0, math.cos(a), math.sin(a))), Vector((0, math.sin(a), -math.cos(a)))


def head_pitch(t):
    return HEAD_READ + (HEAD_SIP - HEAD_READ) * (ramp(t, 0.58, 0.64) - ramp(t, 0.72, 0.78))


def mouth(deg):
    head = HIPS.copy()
    for name, length in avatar.TRUNK[:4]:
        head += length * prone(TRUNK_PITCH[name])[0]
    d, f = prone(deg)
    return head + 0.07 * d + 0.15 * f


MUG_SIP = mouth(HEAD_SIP) + 0.05 * prone(HEAD_SIP)[1]  # just in front of the lips


def page(t):
    """(angle about Y at the spine, width scale) of the turning page."""
    if t < 0.19:
        return 0.0, 1.0
    if t < 0.27:
        return RELEASE * smooth((t - 0.19) / 0.08), 1.0
    if t < 0.29:
        return RELEASE + (-math.pi - RELEASE) * ((t - 0.27) / 0.02) ** 2, 1.0  # falls, speeding up
    # The turned page now lies on the left half. To start the next loop on the right it shrinks
    # into the spine (uncovering identical paper), swings back while collapsed, and regrows.
    tiny = 0.001
    if t < 0.45:
        return -math.pi, 1.0
    if t < 0.47:
        return -math.pi, 1 - (1 - tiny) * ramp(t, 0.45, 0.47)
    if t < 0.49:
        return -math.pi * (1 - ramp(t, 0.47, 0.49)), tiny
    return 0.0, tiny + (1 - tiny) * ramp(t, 0.49, 0.51)


def edge(angle):
    """Pinch point on the turning page's outer edge, and the finger direction there."""
    rot = Matrix.Rotation(angle, 3, "Y")
    pinch = Matrix.Rotation(angle / 2, 3, "Y") @ PINCH_DIR  # the hand turns only half as far as the page
    return HINGE + rot @ Vector((PAGE_W, 0, 0.012)), pinch.normalized()


def mug(t):
    """Mug centre and tilt (rad about X, rim toward the face)."""
    bow = Vector((0, 0, 0.05))
    if t < 0.56 or t >= 0.80:
        return MUG_REST.copy(), 0.0
    if t < 0.64:
        s = ramp(t, 0.56, 0.64)
        return MUG_REST.lerp(MUG_SIP, s) + bow * math.sin(math.pi * s), MUG_TILT * ramp(t, 0.60, 0.64)
    if t < 0.72:
        return MUG_SIP.copy(), MUG_TILT
    s = ramp(t, 0.72, 0.80)
    return MUG_SIP.lerp(MUG_REST, s) + bow * math.sin(math.pi * s), MUG_TILT * (1 - ramp(t, 0.72, 0.76))


def move(a, b, s, lift=0.05):
    """Hand part-way from (tip, dir) a to b, on a path lifted off the page."""
    return a[0].lerp(b[0], s) + Vector((0, 0, lift * math.sin(math.pi * s))), a[1].lerp(b[1], s).normalized()


def right_hand(t):
    rest = (REST_TIP, REST_DIR)
    grip = (MUG_REST - GRIP, GRIP_DIR)
    if 0.15 <= t < 0.19:
        return move(rest, edge(0.0), ramp(t, 0.15, 0.19))
    if 0.19 <= t < 0.27:
        return edge(page(t)[0])
    if 0.27 <= t < 0.32:
        return move(edge(RELEASE), rest, ramp(t, 0.27, 0.32))
    if 0.50 <= t < 0.56:
        return move(rest, grip, ramp(t, 0.50, 0.56))
    if 0.56 <= t < 0.80:
        return mug(t)[0] - GRIP, GRIP_DIR
    if 0.80 <= t < 0.86:
        return move(grip, rest, ramp(t, 0.80, 0.86))
    return rest


def reading_pose(t):
    trunk = {name: prone(deg) for name, deg in TRUNK_PITCH.items()}
    trunk["head"] = prone(head_pitch(t))
    left = lambda v: avatar.side_vec("left", v)
    tip, tip_dir = right_hand(t)
    return {"hips": HIPS, "trunk": trunk, "limbs": {
        "rightArm": (tip, tip_dir, ARM_POLE),
        "leftArm": (left(REST_TIP), REST_DIR, left(ARM_POLE)),
        "rightLeg": (TOE, FOOT_DOWN, KNEE_POLE),
        "leftLeg": (left(TOE), FOOT_DOWN, KNEE_POLE),
    }}


def build_props():
    box("Blanket", (0, -0.025, BLANKET_TOP / 2), (1.30, 1.95, BLANKET_TOP), "blanket")
    box("BookCover", BOOK + Vector((0, 0, 0.013)), (0.31, 0.225, 0.006), "cover")
    for side in (-1, 1):
        box(f"BookHalf{'LR'[side > 0]}", BOOK + Vector((side * PAGE_W / 2, 0, 0.026)), (PAGE_W, 0.21, 0.02), "paper")
    hinge = bpy.data.objects.new("PageHinge", None)
    hinge.location = HINGE
    bpy.context.scene.collection.objects.link(hinge)
    sheet = box("Page", HINGE + Vector((PAGE_W / 2, 0, 0.0015)), (PAGE_W, PAGE_D, 0.003), "paper")
    sheet.parent = hinge
    sheet.matrix_parent_inverse = hinge.matrix_world.inverted()
    mug_obj = cylinder("Mug", MUG_REST, 0.04, 0.09, "mug")
    coffee = cylinder("Coffee", MUG_REST + Vector((0, 0, 0.038)), 0.034, 0.01, "coffee")
    coffee.parent = mug_obj
    coffee.matrix_parent_inverse = mug_obj.matrix_world.inverted()
    return hinge, mug_obj


def animate_props(hinge, mug_obj):
    bpy.context.scene.render.fps = avatar.FPS
    for f in range(READING_FRAMES + 1):
        t = f / READING_FRAMES
        angle, width = page(t)
        hinge.rotation_euler = (0, angle, 0)
        hinge.scale = (width, 1, 1)
        centre, tilt = mug(t)
        mug_obj.location = centre
        mug_obj.rotation_euler = (tilt, 0, 0)
        for obj, paths in ((hinge, ("rotation_euler", "scale")), (mug_obj, ("location", "rotation_euler"))):
            for path in paths:
                obj.keyframe_insert(path, frame=f)
    hinge.animation_data.action.name = "reading_page"
    mug_obj.animation_data.action.name = "reading_mug"


if __name__ == "__main__":
    avatar.reset_scene()
    animate_props(*build_props())
    avatar.export("reading")
