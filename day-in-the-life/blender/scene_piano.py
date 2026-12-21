"""Piano cell: the black grand Krishna plays in the hotel lobby video (a baby grand, 1.48 x 1.55 m), its lid
open on the prop stick, and a black stool. The page presses the keys from his transcribed playing
(tools/export_piano_notes.py -> piano_notes.json) in time with the passage's audio (on_my_way.m4a).

Run:  blender -b --factory-startup -P blender/scene_piano.py   (-> piano.glb)

Frame (Blender, Z-up; the GLB is Y-up): the origin is on the floor under the middle of the keyboard's front edge,
the keyboard runs along x with the low notes at -x, the body is at +y and the player sits at -y facing +y (the
avatar's own facing, so it needs no turn). In the GLB: player at +z facing -z, body at -z.

Nodes the page uses (all translation only, no rotation or scale):
  keys            at the white key tops (KEY_TOP above the floor, the keyboard's front edge)
  key_21..key_108 one per key (A0..C8), children of keys. Each sits at its key's back end (where it goes under
                  the fallboard) on its top surface, so a + rotation about x dips the front: the angle for a dip
                  d is asin(d / length), length WHITE_LEN or BLACK_LEN
  pedal_sustain   the right pedal, at its hinge (a + rotation about x presses it)
  bench           the stool, its node on the floor under the seat
  seat            empty at the stool top centre, where the avatar's hips go
  hand_L_home     empties on the key tops of C3 and C5 (an octave either side of middle C), FINGER_Y behind
  hand_R_home     the front edge
Everything else is one static mesh, `piano`, at the identity.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
import numpy as np
from mathutils import Matrix, Vector

import avatar
from scene_robot import pbr

# Keyboard: a real piano's, in metres. Blender y = 0 is the keys' front edge, + towards the tail.
LOWEST, HIGHEST = 21, 108           # A0, C8
WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)  # pitch classes of the white keys (C D E F G A B)
WHITE_PITCH = 0.0235                # 52 white keys -> 1.222 m
KEY_GAP = 0.001
WHITE_LEN, BLACK_LEN = 0.150, 0.095  # front edge to the fallboard
WHITE_THICK = 0.022
BLACK_RISE = 0.0125                 # black key tops above the white key tops
BLACK_W, BLACK_TOP_W = 0.0125, 0.0095
KEY_TOP = 0.72                      # white key tops above the floor
FINGER_Y = 0.04
# Black key centres from the left edge of their group of white keys (C-E: 3, F-B: 4), in white-key pitches: the
# back of each group is split evenly between its white and black keys (5 slots for C-E, 7 for F-B).
BLACK_OFFSET = {1: 1.5 * 3 / 5, 3: 3.5 * 3 / 5, 6: 1.5 * 4 / 7, 8: 3.5 * 4 / 7, 10: 5.5 * 4 / 7}
KEYBOARD_W = 52 * WHITE_PITCH

# Case
CASE_W = 1.48
BODY_FRONT, TAIL = 0.18, 1.53       # the body: from behind the fallboard to the tail (the key slip is at -0.02)
RIM_BOTTOM, RIM_TOP, RIM_T = 0.64, 0.985, 0.04
SOUNDBOARD_Z, PLATE_Z, STRING_Z = 0.80, 0.875, 0.885
DECK_BACK = 0.40                    # the solid front part of the body (under the music desk) ends here
LID_T, LID_ANGLE, FLAP_BACK = 0.018, math.radians(30), 0.40  # the lid's front flap, folded back, ends at FLAP_BACK
PROP_Y, PROP_INSET = 0.75, 0.08     # the prop stick: its foot on the treble rim, its top this far in from the lid's edge
# The plan outline's curved treble side and tail, (u, v) in [0, 1] across the width (bass edge 0) and along the
# body (front 0): straight, a convex shoulder, the long concave bentside, the round tail, into the bass side.
BENTSIDE = [(1.00, 0.18), (0.955, 0.32), (0.865, 0.45), (0.75, 0.59), (0.655, 0.73), (0.585, 0.85),
            (0.50, 0.945), (0.37, 0.995), (0.22, 1.0), (0.09, 0.975), (0.0, 0.91)]
LEGS = [(-0.64, 0.32), (0.64, 0.32), (-0.27, 1.37)]  # (x, y): bass and treble front, tail
LYRE_Y = 0.32
STOOL_Y, SEAT_TOP, SEAT_R = -0.48, 0.50, 0.165


def materials():
    """Colours are linear. Lacquer: near-black with a clear coat (KHR_materials_clearcoat)."""
    return {
        "lacquer": pbr("lacquer", (0.006, 0.006, 0.007), 0.18, coat=1.0),
        "ivory": pbr("ivory", (0.80, 0.76, 0.64), 0.32),
        "ebony": pbr("ebony", (0.012, 0.012, 0.012), 0.28),
        "brass": pbr("brass", (0.78, 0.55, 0.25), 0.28, metallic=1.0),
        "plate": pbr("plate", (0.55, 0.40, 0.16), 0.35, metallic=0.9),
        "steel": pbr("string_steel", (0.70, 0.70, 0.72), 0.3, metallic=1.0),
        "copper": pbr("string_copper", (0.75, 0.40, 0.20), 0.35, metallic=1.0),
        "spruce": pbr("spruce", (0.60, 0.40, 0.17), 0.55),
        "felt": pbr("felt", (0.12, 0.008, 0.01), 0.95),  # the dark red strip behind the keys
        "black_felt": pbr("black_felt", (0.02, 0.02, 0.02), 0.95),
        "satin": pbr("satin_black", (0.012, 0.012, 0.012), 0.45),
    }


# ---- mesh helpers -------------------------------------------------------------------------------------------

def mesh_object(name, verts, faces, mat, bevel=0.0, segments=3):
    """An object at the identity from vertices and faces; bevel > 0 rounds its edges sharper than 30 deg
    (keeping the flat faces flat). Smooth-shaded, with edges sharper than 35 deg kept sharp."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    me.validate()
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    if bevel:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width, mod.segments, mod.limit_method, mod.harden_normals = bevel, segments, "ANGLE", True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier="Bevel")
    return obj


def prism(outline, z0, z1):
    """Vertices and faces of a counter-clockwise plan polygon extruded from z0 to z1."""
    n = len(outline)
    verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    faces = [list(range(n))[::-1], list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return verts, faces


def solid(name, outline, z0, z1, mat, bevel=0.0):
    return mesh_object(name, *prism(outline, z0, z1), mat, bevel)


def block(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.0):
    return solid(name, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1, mat, bevel)


def tapered(name, x, y, z0, z1, w0, w1, mat, d0=None, d1=None):
    """A square (or w x d) post from z0 (w0 wide) to z1 (w1 wide), centred on (x, y)."""
    d0, d1 = d0 or w0, d1 or w1
    rect = lambda w, d, z: [(x - w / 2, y - d / 2, z), (x + w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z), (x - w / 2, y + d / 2, z)]  # noqa: E731
    verts = rect(w0, d0, z0) + rect(w1, d1, z1)
    faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    return mesh_object(name, verts, faces, mat)


def rod(name, a, b, radius, mat, vertices=12):
    """A cylinder from point a to point b."""
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=(b - a).length)
    obj = bpy.context.object
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (b - a).normalized().to_track_quat("Z", "Y")
    obj.location = (a + b) / 2
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.data.shade_smooth()
    obj.data.set_sharp_from_angle(angle=math.radians(35))
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def joined(parts, name):
    """Join the parts into one object at the identity (one draw call per material)."""
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = obj.data.name = name
    return obj


# ---- plan outline -------------------------------------------------------------------------------------------

def hermite(points, t0, t1, per=16):
    """Points along a cubic Hermite curve through `points` (Catmull-Rom tangents, t0 / t1 the end directions)."""
    p = np.array(points, float)
    tan = np.zeros_like(p)
    tan[1:-1] = (p[2:] - p[:-2]) / 2
    tan[0], tan[-1] = np.array(t0) * np.linalg.norm(p[1] - p[0]), np.array(t1) * np.linalg.norm(p[-1] - p[-2])
    s = np.linspace(0, 1, per, endpoint=False)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    segs = [h00 * p[i] + h10 * tan[i] + h01 * p[i + 1] + h11 * tan[i + 1] for i in range(len(p) - 1)]
    return np.concatenate(segs + [p[-1:]])


def case_outline():
    """The body's plan outline, counter-clockwise: front edge, straight treble side, bentside and tail
    (BENTSIDE), straight bass side."""
    curve = hermite(BENTSIDE, (0, 1), (0, -1))
    uv = np.concatenate([[(0.0, 0.0), (1.0, 0.0)], curve])
    return np.stack([-CASE_W / 2 + uv[:, 0] * CASE_W, BODY_FRONT + uv[:, 1] * (TAIL - BODY_FRONT)], axis=1)


def inset(ring, d):
    """The counter-clockwise ring moved inwards by d (mitred corners)."""
    edge = np.roll(ring, -1, axis=0) - ring
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1) / np.linalg.norm(edge, axis=1)[:, None]  # left = inwards
    before, after = np.roll(normal, 1, axis=0), normal
    return ring + d * (before + after) / (1 + (before * after).sum(1))[:, None]


def clip(ring, y, side):
    """The part of the ring at or behind y (side +1) or in front of it (side -1): Sutherland-Hodgman against
    one line."""
    out = []
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        if (p[1] - y) * side >= 0:
            out.append(p)
        if (p[1] - y) * (q[1] - y) < 0:
            out.append(p + (q - p) * (y - p[1]) / (q[1] - p[1]))
    return np.array(out)


def back_y(ring, x):
    """The largest y where the vertical line at x crosses the ring."""
    p, q = ring, np.roll(ring, -1, axis=0)
    cross = (p[:, 0] - x) * (q[:, 0] - x) <= 0
    t = (x - p[cross, 0]) / np.where(q[cross, 0] == p[cross, 0], 1, q[cross, 0] - p[cross, 0])
    return (p[cross, 1] + t * (q[cross, 1] - p[cross, 1])).max()


# ---- keyboard -----------------------------------------------------------------------------------------------

def key_layout():
    """{midi: (x centre, black?)}, the white keys WHITE_PITCH apart and centred on x = 0."""
    whites = [m for m in range(LOWEST, HIGHEST + 1) if m % 12 in WHITE_PCS]
    x = {m: (i + 0.5 - len(whites) / 2) * WHITE_PITCH for i, m in enumerate(whites)}
    layout = {m: (x[m], False) for m in whites}
    for m in range(LOWEST, HIGHEST + 1):
        if m % 12 not in WHITE_PCS:
            group = m - m % 12 + (0 if m % 12 < 5 else 5)  # the C or F that starts this black key's group
            left = x[min(whites)] - WHITE_PITCH / 2 + (whites.index(group) if group in x else -2) * WHITE_PITCH
            layout[m] = (left + BLACK_OFFSET[m % 12] * WHITE_PITCH, True)  # A#0's group starts at a missing F0
    return layout


def white_outline(m, layout):
    """Plan of a white key relative to its node (x centre, back end): full width at the front, narrowed at the
    back to clear the black keys beside it."""
    x, half, notch = layout[m][0], WHITE_PITCH / 2 - KEY_GAP / 2, -BLACK_LEN - KEY_GAP
    left, right = -half, half
    if m - 1 in layout and layout[m - 1][1]:
        left = layout[m - 1][0] + BLACK_W / 2 + KEY_GAP - x
    if m + 1 in layout and layout[m + 1][1]:
        right = layout[m + 1][0] - BLACK_W / 2 - KEY_GAP - x
    pts = [(-half, -WHITE_LEN), (half, -WHITE_LEN), (half, notch), (right, notch), (right, 0), (left, 0), (left, notch), (-half, notch)]
    return [p for i, p in enumerate(pts) if np.abs(np.subtract(p, pts[i - 1])).max() > 1e-9]  # drop repeats


def black_key_mesh():
    """A black key relative to its node (top back edge): narrower on top, its top face set back at the front."""
    z0, wb, wt = -(BLACK_RISE + WHITE_THICK), BLACK_W / 2, BLACK_TOP_W / 2
    verts = [(-wb, -BLACK_LEN, z0), (wb, -BLACK_LEN, z0), (wb, 0, z0), (-wb, 0, z0),
             (-wt, -BLACK_LEN + 0.004, 0), (wt, -BLACK_LEN + 0.004, 0), (wt, 0, 0), (-wt, 0, 0)]
    faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    return verts, faces


def build_keys(mat):
    """The `keys` node at the white key tops and 88 key nodes under it; keys of the same shape share a mesh."""
    keys = bpy.data.objects.new("keys", None)
    bpy.context.collection.objects.link(keys)
    keys.location = (0, 0, KEY_TOP)
    layout, shared = key_layout(), {}
    for m, (x, black) in layout.items():
        shape = "black" if black else tuple(np.round(white_outline(m, layout), 6).ravel())
        if shape not in shared:
            if black:
                obj = mesh_object(f"key_{m}", *black_key_mesh(), mat["ebony"])
            else:
                obj = solid(f"key_{m}", white_outline(m, layout), -WHITE_THICK, 0, mat["ivory"], bevel=0.0008)
            shared[shape] = obj.data
        else:
            obj = bpy.data.objects.new(f"key_{m}", shared[shape])
            bpy.context.collection.objects.link(obj)
        obj.parent = keys
        obj.location = (x, WHITE_LEN, BLACK_RISE if black else 0.0)
    return layout


# ---- case ---------------------------------------------------------------------------------------------------

def rim(outer, inner, mat):
    """The case: outer wall, top edge and inner wall of the rim, and its bottom, as one closed shell over the
    soundboard."""
    n = len(outer)
    verts = ([(x, y, RIM_BOTTOM) for x, y in outer] + [(x, y, RIM_TOP) for x, y in outer] +
             [(x, y, RIM_TOP) for x, y in inner] + [(x, y, SOUNDBOARD_Z) for x, y in inner])
    ring = lambda a, b: [[a + i, a + (i + 1) % n, b + (i + 1) % n, b + i] for i in range(n)]  # noqa: E731
    faces = ring(0, n) + ring(n, 2 * n) + ring(2 * n, 3 * n) + [list(range(n))[::-1]]
    return mesh_object("rim", verts, faces, mat, bevel=0.006)


def build_case(mat):
    outer = case_outline()
    inner = inset(outer, RIM_T)
    hw, kw = CASE_W / 2, KEYBOARD_W / 2 + 0.002
    parts = [rim(outer, inner, mat["lacquer"]),
             solid("soundboard", inner, SOUNDBOARD_Z - 0.01, SOUNDBOARD_Z, mat["spruce"]),
             block("deck", -hw + RIM_T, hw - RIM_T, BODY_FRONT + RIM_T - 0.001, DECK_BACK, SOUNDBOARD_Z, RIM_TOP - 0.02, mat["lacquer"]),
             # in front of the body: the keybed under the keys, the key slip, the cheek blocks, the fallboard
             block("keybed", -kw, kw, -0.02, BODY_FRONT, 0.62, KEY_TOP - WHITE_THICK - 0.001, mat["lacquer"]),
             block("key_slip", -kw, kw, -0.02, -0.002, 0.66, KEY_TOP - 0.015, mat["lacquer"], bevel=0.002),
             block("cheek_bass", -hw, -kw, -0.02, BODY_FRONT, 0.62, 0.765, mat["lacquer"], bevel=0.008),
             block("cheek_treble", kw, hw, -0.02, BODY_FRONT, 0.62, 0.765, mat["lacquer"], bevel=0.008),
             block("key_felt", -kw, kw, WHITE_LEN + 0.001, 0.156, KEY_TOP - WHITE_THICK, 0.736, mat["felt"]),
             block("fallboard", -kw, kw, 0.153, BODY_FRONT, 0.736, 0.86, mat["lacquer"], bevel=0.003)]

    # Inside: the cast-iron plate (a band along the rim, a front bar and three struts), strings, damper rail
    plate_in = inset(inner, 0.07)
    n = len(inner)
    verts = [(x, y, z) for z in (PLATE_Z - 0.012, PLATE_Z) for ring in (inner, plate_in) for x, y in ring]
    ring = lambda a, b: [[a + i, a + (i + 1) % n, b + (i + 1) % n, b + i] for i in range(n)]  # noqa: E731
    faces = ring(3 * n, n) + ring(2 * n, 3 * n) + ring(0, 2 * n) + ring(n, 0)  # inner wall, top, outer wall, bottom
    parts.append(mesh_object("plate_band", verts, faces, mat["plate"]))
    parts.append(block("plate_bar", -hw + RIM_T, hw - RIM_T, DECK_BACK, DECK_BACK + 0.10, PLATE_Z - 0.03, PLATE_Z, mat["plate"]))
    for i, (x0, x1) in enumerate([(-0.25, -0.45), (0.10, -0.02), (0.42, 0.30)]):
        y0, y1 = DECK_BACK + 0.09, back_y(plate_in, x1) + 0.02
        d = np.array([x1 - x0, y1 - y0]) / math.hypot(x1 - x0, y1 - y0)
        side = np.array([-d[1], d[0]]) * 0.03
        quad = [(x0, y0) - side, (x0, y0) + side, (x1, y1) + side, (x1, y1) - side]
        (ax, ay), (bx, by) = quad[1] - quad[0], quad[2] - quad[1]
        quad = [tuple(p) for p in (quad if ax * by - ay * bx > 0 else quad[::-1])]  # counter-clockwise
        parts.append(solid(f"strut{i}", quad, PLATE_Z - 0.03, PLATE_Z, mat["plate"]))
    for k in range(88):
        x = -0.60 + k * 1.20 / 87
        y1 = back_y(inner, x) - 0.08
        assert y1 > DECK_BACK + 0.10, (k, y1)
        parts.append(block(f"string{k}", x - 0.0008, x + 0.0008, DECK_BACK + 0.06, y1, STRING_Z, STRING_Z + 0.0016,
                           mat["copper"] if k < 20 else mat["steel"]))
    parts.append(block("damper_rail", -0.60, 0.42, DECK_BACK + 0.12, DECK_BACK + 0.15, STRING_Z + 0.002, STRING_Z + 0.02, mat["black_felt"]))

    # Music desk on the deck, leaning back 15 deg, with its ledge
    tilt = Matrix.Translation((0, DECK_BACK - 0.10, RIM_TOP - 0.02)) @ Matrix.Rotation(math.radians(-15), 4, "X")
    for name, size, at in (("music_desk", (0.80, 0.018, 0.30), (0, 0, 0.17)), ("music_ledge", (0.80, 0.06, 0.014), (0, -0.03, 0.02))):
        obj = block(name, -size[0] / 2, size[0] / 2, -size[1] / 2, size[1] / 2, -size[2] / 2, size[2] / 2, mat["lacquer"], bevel=0.003)
        obj.data.transform(tilt @ Matrix.Translation(at))
        parts.append(obj)

    parts += build_lid(outer, mat)
    parts += build_legs(mat) + build_lyre(mat)
    return joined(parts, "piano")


def build_lid(outer, mat):
    """The lid behind the front flap, the flap folded back on top of it, hinged on the bass edge of the rim top
    and turned up LID_ANGLE; and the prop stick from the treble rim to the lid's underside."""
    hw = CASE_W / 2
    main = solid("lid", clip(outer, FLAP_BACK, 1), RIM_TOP, RIM_TOP + LID_T, mat["lacquer"], bevel=0.004)
    folded = clip(clip(outer, FLAP_BACK, 1), 2 * FLAP_BACK - BODY_FRONT, -1)  # the flap's width, kept on the lid
    flap = solid("lid_flap", folded, RIM_TOP + LID_T, RIM_TOP + 2 * LID_T, mat["lacquer"], bevel=0.004)
    hinge = Matrix.Translation((-hw, 0, RIM_TOP)) @ Matrix.Rotation(-LID_ANGLE, 4, "Y") @ Matrix.Translation((hw, 0, -RIM_TOP))
    for obj in (main, flap):
        obj.data.transform(hinge)
    edge = back_x(outer, PROP_Y)  # the treble rim's outer edge
    r = edge + hw - PROP_INSET    # the stick's top, on the lid's underside, this far from the hinge
    foot = (edge - 0.03, PROP_Y, RIM_TOP)
    top = (-hw + r * math.cos(LID_ANGLE), PROP_Y, RIM_TOP + r * math.sin(LID_ANGLE))  # leans in, as the lid swings in
    return [main, flap, rod("prop_stick", foot, top, 0.011, mat["lacquer"])]


def back_x(ring, y):
    """The largest x where the horizontal line at y crosses the ring (the treble side)."""
    return back_y(ring[:, ::-1], y)


def build_legs(mat):
    """Three tapered legs with brass ferrules and casters."""
    parts = []
    for i, (x, y) in enumerate(LEGS):
        parts += [block(f"leg_top{i}", x - 0.075, x + 0.075, y - 0.075, y + 0.075, RIM_BOTTOM - 0.045, RIM_BOTTOM, mat["lacquer"], bevel=0.006),
                  tapered(f"leg{i}", x, y, 0.105, RIM_BOTTOM - 0.045, 0.068, 0.10, mat["lacquer"]),
                  tapered(f"ferrule{i}", x, y, 0.066, 0.105, 0.062, 0.07, mat["brass"]),
                  block(f"caster_fork{i}", x - 0.02, x + 0.02, y - 0.03, y + 0.03, 0.058, 0.066, mat["brass"]),
                  rod(f"caster{i}", (x - 0.012, y, 0.029), (x + 0.012, y, 0.029), 0.029, mat["brass"], vertices=20)]
    return parts


def build_lyre(mat):
    """The pedal lyre under the keyboard: top block, two posts, pedal box, braces to the case, and the soft
    and middle pedals (the sustain pedal is its own node, build_sustain_pedal)."""
    y = LYRE_Y
    parts = [block("lyre_top", -0.13, 0.13, y - 0.04, y + 0.04, RIM_BOTTOM - 0.04, RIM_BOTTOM, mat["lacquer"], bevel=0.005),
             block("pedal_box", -0.14, 0.14, y - 0.055, y + 0.055, 0.065, 0.14, mat["lacquer"], bevel=0.006)]
    for i, x in enumerate((-0.075, 0.075)):
        parts.append(tapered(f"lyre_post{i}", x, y, 0.14, RIM_BOTTOM - 0.04, 0.03, 0.036, mat["lacquer"], 0.025, 0.03))
        parts.append(rod(f"lyre_brace{i}", (x * 0.6, y + 0.05, 0.12), (x * 0.6, 0.80, RIM_BOTTOM), 0.008, mat["lacquer"]))
    for name, x in (("pedal_soft", -0.06), ("pedal_middle", 0.0)):
        parts.append(pedal_plate(name, x, mat))
    return parts


def pedal_plate(name, x, mat):
    """A brass pedal from the pedal box's front (y = LYRE_Y - 0.055) 0.11 forward, at z 0.085."""
    y0 = LYRE_Y - 0.055
    return block(name, x - 0.014, x + 0.014, y0 - 0.11, y0, 0.085, 0.097, mat["brass"], bevel=0.003)


def build_sustain_pedal(mat):
    """The right pedal as its own node at its hinge (the pedal box's front, at the pedal's top)."""
    obj = pedal_plate("pedal_sustain", 0.06, mat)
    hinge = Vector((0.06, LYRE_Y - 0.055, 0.097))
    obj.data.transform(Matrix.Translation(-hinge))
    obj.location = hinge


def build_stool(mat):
    """A round black stool: seat, four splayed legs, a ring of rungs. Its node is on the floor under the seat."""
    centre = Vector((0, STOOL_Y, 0))
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=SEAT_R, depth=0.05, location=centre + Vector((0, 0, SEAT_TOP - 0.025)))
    seat = bpy.context.object
    bpy.ops.object.transform_apply(location=True)
    seat.data.materials.append(mat)
    mod = seat.modifiers.new("Bevel", "BEVEL")
    mod.width, mod.segments, mod.limit_method, mod.harden_normals = 0.008, 3, "ANGLE", True
    seat.data.shade_smooth()
    bpy.ops.object.modifier_apply(modifier="Bevel")
    parts = [seat]
    feet = [Vector((math.cos(a), math.sin(a), 0)) for a in np.radians([45, 135, 225, 315])]
    at = lambda f, z: centre + f * (0.11 + (0.175 - 0.11) * (SEAT_TOP - 0.05 - z) / (SEAT_TOP - 0.05)) + Vector((0, 0, z))  # noqa: E731
    for i, f in enumerate(feet):
        parts.append(rod(f"stool_leg{i}", at(f, 0), at(f, SEAT_TOP - 0.05), 0.016, mat))
        parts.append(rod(f"stool_rung{i}", at(f, 0.17), at(feet[(i + 1) % 4], 0.17), 0.01, mat))
    bench = joined(parts, "bench")
    bench.data.transform(Matrix.Translation(-centre))
    bench.location = centre


def empty(name, location):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.location = location


def build():
    mat = materials()
    layout = build_keys(mat)
    build_case(mat)
    build_sustain_pedal(mat)
    build_stool(mat["satin"])
    empty("seat", (0, STOOL_Y, SEAT_TOP))
    empty("hand_L_home", (layout[48][0], FINGER_Y, KEY_TOP))
    empty("hand_R_home", (layout[72][0], FINGER_Y, KEY_TOP))


if __name__ == "__main__":
    avatar.reset_scene()
    build()
    avatar.export("piano")
