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
from mathutils import Matrix, Vector, noise

import avatar
from shapes import (PALETTE, box, finish, lay_texture, material, photo_material, shade_contacts, smooth_and_apply,
                    soft_box)
from shapes import mug as mug_prop

READING_FRAMES = 240  # 10 s loop
BLANKET_TOP = 0.01
TRUNK_PITCH = {"hips": 0, "spine": 20, "chest": 38, "neck": 45}  # degrees above horizontal: shoulders high enough for the
# upper arms to stand on the elbows (shoulders ~ BLANKET_TOP + elbow radius + upper arm above the blanket)
HEAD_READ, HEAD_SIP = 25, 45  # head pitch: looking down at the book / tipped back to sip

BOOK = Vector((0, 0.68, 0))  # spine of the open book, on the blanket
READ_GAP = 0.094  # the lips this far behind the book's spine while reading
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
GRIP = 0.05 * GRIP_DIR - Vector((0, 0, 0.02))  # mug centre relative to the hand tip while held: the hand round the
# mug's upper half, so the edge of the (thumb-up) hand stays off the blanket
PALM_DOWN = Vector((0, 0, -1))
MUG_PALM = Vector((-1, -1, 0)).normalized()  # the right palm on the mug's back-right, thumb up
MUG_TILT = math.radians(35)                  # rim toward the face while sipping
KNEE_POLE = Vector((0, 0, -1))
ANKLE_UP = 0.075                             # ankle joints above the blanket, the shins lying on it

PALETTE.update({"cover": (0.10, 0.018, 0.016), "mug": (0.62, 0.60, 0.55), "coffee": (0.035, 0.015, 0.006)})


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


def lips_offset(deg):
    """The lips relative to the hips joint, the head pitched `deg`."""
    head = Vector()
    for name, length in avatar.TRUNK[:4]:
        head += length * prone(TRUNK_PITCH[name])[0]
    d, f = prone(deg)
    return head + avatar.MOUTH.z * d + avatar.MOUTH.y * f


# The pelvis rests on the blanket, placed so the lips are READ_GAP behind the book while reading.
HIPS = Vector((0, BOOK.y - READ_GAP - lips_offset(HEAD_READ).y, BLANKET_TOP + avatar.PRONE_DEPTH))
# Legs straight back (knees just soft, so they bend down onto the blanket, not up), toes pointed and resting on it.
_hip = HIPS + avatar.side_vec("right", avatar.HIP_JOINT)
_drop = BLANKET_TOP + ANKLE_UP - _hip.z
ANKLE = _hip + Vector((0.01, -math.sqrt((0.997 * (avatar.UPPER_LEG + avatar.LOWER_LEG)) ** 2 - 0.01 ** 2 - _drop ** 2), _drop))
_s = (ANKLE_UP - avatar.TOE_HEIGHT) / avatar.FOOT
FOOT_DOWN = Vector((0, -math.sqrt(1 - _s * _s), -_s))
TOE = ANKLE + avatar.FOOT * FOOT_DOWN


def mouth(deg):
    return HIPS + lips_offset(deg)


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


def right_palm(t):
    """Palm down on the book (resting, turning the page), turned to the mug's side, thumb up, while holding it."""
    holding = ramp(t, 0.50, 0.56) - ramp(t, 0.80, 0.86)
    return PALM_DOWN.lerp(MUG_PALM, holding).normalized()


def reading_pose(t):
    trunk = {name: prone(deg) for name, deg in TRUNK_PITCH.items()}
    trunk["head"] = prone(head_pitch(t))
    left = lambda v: avatar.side_vec("left", v)
    tip, tip_dir = right_hand(t)
    return {"hips": HIPS, "trunk": trunk, "limbs": {
        "rightArm": (tip, tip_dir, ARM_POLE, right_palm(t)),
        "leftArm": (left(REST_TIP), REST_DIR, left(ARM_POLE), PALM_DOWN),
        "rightLeg": (TOE, FOOT_DOWN, KNEE_POLE),
        "leftLeg": (left(TOE), FOOT_DOWN, KNEE_POLE),
    }}


def build_blanket():
    """A picnic blanket, flat under the reader, rucked up a little elsewhere, its hem down on the grass."""
    x0, y0, y1 = 0.72, TOE.y - 0.14, 0.98  # it reaches past the toes, and past the book at the head end
    step, verts = 0.025, []
    nx, ny = round(2 * x0 / step), round((y1 - y0) / step)
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = -x0 + 2 * x0 * i / nx, y0 + (y1 - y0) * j / ny
            clear = smooth((abs(x) - 0.38) / 0.2)  # 0 under the reader, the book and the mug
            ruck = noise.noise(Vector((1.7 * x + 0.8 * y, 6 * x - 1.5 * y, 3.1))) + 0.4 * noise.noise(Vector((9 * x, 7 * y, 0)))
            hem = min(x0 - abs(x), y - y0, y1 - y)
            z = BLANKET_TOP + 0.028 * clear * max(0.0, ruck) - 0.012 * (1 - smooth(hem / 0.05))
            verts.append((x + 0.012 * noise.noise(Vector((0, 3 * y, 5))), y + 0.012 * noise.noise(Vector((3 * x, 0, 9))), z))
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    me = bpy.data.meshes.new("Blanket")
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Blanket", me)
    bpy.context.scene.collection.objects.link(obj)
    finish(smooth_and_apply(obj), "Blanket", photo_material("gingham", 0.95))
    lay_texture(obj, 0.62)


def print_page(obj, x0, width):
    """Lay the printed page over the sheet's or block's faces, `width` m wide from world x = x0."""
    uv = obj.data.uv_layers.active
    for poly in obj.data.polygons:
        for loop in poly.loop_indices:
            co = obj.matrix_world @ obj.data.vertices[obj.data.loops[loop].vertex_index].co
            u, v = (co.x - x0) / width, (co.y - BOOK.y) / PAGE_D + 0.5
            uv.data[loop].uv = (u, v) if abs(poly.normal.z) > 0.5 else (0.02, 0.98)  # the block's edges are blank
    return obj


def build_props():
    build_blanket()
    for name, roughness in (("cover", 0.6), ("mug", 0.18), ("coffee", 0.05)):
        material(name).node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = roughness
    soft_box("BookCover", BOOK + Vector((0, 0, 0.013)), (0.31, 0.225, 0.006), "cover", 0.002)
    page_print = photo_material("page", 0.85, bumps=False)
    for side in (-1, 1):
        half = soft_box(f"BookHalf{'LR'[side > 0]}", BOOK + Vector((side * PAGE_W / 2, 0, 0.026)), (PAGE_W, 0.21, 0.02), page_print, 0.0025)
        print_page(half, min(0, side * PAGE_W), PAGE_W)
    hinge = bpy.data.objects.new("PageHinge", None)
    hinge.location = HINGE
    bpy.context.scene.collection.objects.link(hinge)
    sheet = box("Page", HINGE + Vector((PAGE_W / 2, 0, 0.0008)), (PAGE_W, PAGE_D, 0.0006), page_print)
    print_page(sheet, 0, PAGE_W)
    sheet.parent = hinge
    sheet.matrix_parent_inverse = Matrix.Translation(-HINGE)
    return hinge, mug_prop("Mug", MUG_REST, "mug", "coffee", 135)  # the handle on the far side from his palm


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
    props = build_props()
    shade_contacts(distance=0.12, skip=("Page",))
    animate_props(*props)
    avatar.export("reading")
