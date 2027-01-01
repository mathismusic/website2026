"""Scene: furiously typing at a desk. Props here; the typing motion is
recorded onto the shared avatar by build_avatar.py.

Run:  blender -b --factory-startup -P blender/scene_desk.py   (props -> desk.glb)

Frame (Blender, Z-up; the GLB is Y-up, Blender (x, y, z) -> GLB (x, z, -y)): the origin is on the floor under the
chair, the typist sits facing +y (the avatar's own facing), so in the GLB the typist is at +z facing -z, and x runs
left to right as the typist sees it.

Nodes the page and the typing planner (tools/typing_hands.py) use:
  keyboard   a tenkeyless US ANSI keyboard (87 keys at U = 19.05 mm pitch, the standard KLE layout in ROWS) in a slim
             case on the desk. The node is the case's mesh, placed at the home position: on the key-top plane, midway
             between the tops of F and J, on the typist's centre line. GLB translation (0, KEY_TOP, -HOME_ROW_Y), no
             rotation or scale, so its local axes are the scene's.
  <code>     one node per key, named by its KeyboardEvent.code (Escape, F1..F12, PrintScreen, ScrollLock, Pause,
             Backquote, Digit0..Digit9, Minus, Equal, Backspace, Tab, KeyA..KeyZ, BracketLeft, BracketRight,
             Backslash, CapsLock, Semicolon, Quote, Enter, ShiftLeft, ShiftRight, Comma, Period, Slash, ControlLeft,
             MetaLeft, AltLeft, Space, AltRight, MetaRight, ContextMenu, ControlRight, Insert, Home, PageUp, Delete,
             End, PageDown, ArrowUp, ArrowLeft, ArrowDown, ArrowRight). They are the keyboard's children, and its only
             ones. Each sits at its keycap's top centre with a translation only, in the keyboard's frame:
                 GLB (x, 0, z) = ((cx - 6.75) U, 0, (cy - 4) U),  so in the desk scene (x, KEY_TOP, z - HOME_ROW_Y)
             where (cx, cy) is the key's centre in key units measured from the top-left corner of Escape, KLE-style:
             cx along the rows, cy down the rows towards the typist (ROWS, layout()). So the rows run along +x, the
             function row is furthest from the typist (-z), the space bar nearest (+z), and every key top is level at
             the keyboard's y = 0 (KEY_TOP above the floor; no typing angle). Moving a key down its local -y by
             TRAVEL presses it. A key's size is its mesh's bounds: the cap's base is (w U - KEY_GAP) x (U - KEY_GAP)
             for a w-unit key, centred on the node, from y = -CAP_H up to its top (CAP_TAPER smaller on every side)
             at y = 0.
  Screen     the monitor's visible display: one quad facing the typist (+z in the GLB), its node at the display's
             centre SCREEN_CENTRE, SCREEN_W x SCREEN_H (16:9). TEXCOORD_0 runs u = 0..1 left to right and v = 0..1
             bottom to top as the typist sees it, in the GLB's own data (the exporter writes Blender's v as 1 - v, so
             the Blender UV map is stored the other way up): a three.js CanvasTexture with its default flipY = true
             shows upright on it. Its material is 'screen' (the page shows its emissive colour, or a canvas).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bmesh
import bpy
from mathutils import Vector

import avatar
from avatar import FWD, UP, turn
from shapes import (PALETTE, cushion, cylinder, ellipsoid, lay_texture, material, mug, photo_material, shade_contacts,
                    slab, soft_box, tube)

TYPING_FRAMES = 48  # 2 s loop

SEAT_TOP, KEY_TOP = 0.455, 0.76  # chair seat and the key tops (ChairSeat and the keyboard below)
HIPS = (0, 0, SEAT_TOP + avatar.SEAT_DEPTH)  # sitting on the seat
# Right-side rest targets (left is mirrored): fingertips on the home row (the pads 1 cm over the key tops), the wrist
# a hand's length back, hovering at WRIST_Z, palms down; toe on the floor; elbow/knee poles.
HAND_TIP = Vector((0.10, 0.39, KEY_TOP + 0.01))
WRIST_Z = 0.80
WRIST = HAND_TIP + Vector((0.01, -math.sqrt(avatar.HAND ** 2 - 0.01 ** 2 - (WRIST_Z - HAND_TIP.z) ** 2), WRIST_Z - HAND_TIP.z))
PALM = Vector((-0.3, 0, -1)).normalized()  # down, a little toward the other hand
ELBOW_POLE = Vector((0.02, 0.08, -0.22))
TOE = Vector((0.10, 0.54, 0.04))
KNEE_POLE = Vector((0, 0.40, -0.02))

DESK_TOP = 0.74

# Keyboard (m). Every key cap is KEY_GAP short of the pitch, so a 1u cap's base is 18 mm square.
U, KEY_GAP = 0.01905, 0.00105
CAP_H, CAP_TAPER, CAP_ROUND = 0.010, 0.0025, 0.0008  # cap height; its top is CAP_TAPER in from its base on each side
TRAVEL = 0.003            # a pressed key moves down this far (the page does it)
HOME = (6.75, 4.0)        # the home position in key units: midway between F (cx 5.25) and J (8.25), home row centre
HOME_ROW_Y = 0.386        # ... this far in front of the chair: under the typing clip's index fingertips (FK, 0.3862)
CASE_BORDER, CASE_ROUND = 0.008, 0.003  # the case reaches this far beyond the outer keys; its edges' rounding
CAP_CLEAR = 0.001         # the case top is this far under the caps

# Monitor display: 16:9, a 24-inch class panel, 2 mm in front of the monitor body (MonitorBody below).
SCREEN_W, SCREEN_H = 0.528, 0.297
SCREEN_CENTRE = (0, 0.783, 1.02)

PALETTE.update({
    "aluminium": (0.72, 0.72, 0.73), "chrome": (0.80, 0.80, 0.81), "black": (0.018, 0.018, 0.02), "steel": (0.03, 0.03, 0.033),
    "mug": (0.62, 0.60, 0.55), "coffee": (0.035, 0.015, 0.006),
    "keycap": (0.028, 0.028, 0.031), "keycap_mod": (0.075, 0.075, 0.082), "keycap_accent": (0.62, 0.13, 0.03),
    "keyboard_case": (0.50, 0.50, 0.52),
})


def keys(codes, width=1):
    return [(code, width) for code in codes.split()]


def gap(width):
    return [(None, width)]


# The ANSI tenkeyless layout (KLE's standard one): per row, its top edge (key units below the top of the function
# row) and its keys left to right as (KeyboardEvent.code, width in units); a None code is a gap.
ROWS = [
    (0.0, keys("Escape") + gap(1) + keys("F1 F2 F3 F4") + gap(0.5) + keys("F5 F6 F7 F8") + gap(0.5)
     + keys("F9 F10 F11 F12") + gap(0.25) + keys("PrintScreen ScrollLock Pause")),
    (1.5, keys("Backquote Digit1 Digit2 Digit3 Digit4 Digit5 Digit6 Digit7 Digit8 Digit9 Digit0 Minus Equal")
     + keys("Backspace", 2) + gap(0.25) + keys("Insert Home PageUp")),
    (2.5, keys("Tab", 1.5) + keys("KeyQ KeyW KeyE KeyR KeyT KeyY KeyU KeyI KeyO KeyP BracketLeft BracketRight")
     + keys("Backslash", 1.5) + gap(0.25) + keys("Delete End PageDown")),
    (3.5, keys("CapsLock", 1.75) + keys("KeyA KeyS KeyD KeyF KeyG KeyH KeyJ KeyK KeyL Semicolon Quote")
     + keys("Enter", 2.25)),
    (4.5, keys("ShiftLeft", 2.25) + keys("KeyZ KeyX KeyC KeyV KeyB KeyN KeyM Comma Period Slash")
     + keys("ShiftRight", 2.75) + gap(1.25) + keys("ArrowUp")),
    (5.5, keys("ControlLeft MetaLeft AltLeft", 1.25) + keys("Space", 6.25)
     + keys("AltRight MetaRight ContextMenu ControlRight", 1.25) + gap(0.25) + keys("ArrowLeft ArrowDown ArrowRight")),
]
BOARD_W, BOARD_D = 18.25, 6.5  # the keys' extent in units
PUNCTUATION = {"Backquote", "Minus", "Equal", "BracketLeft", "BracketRight", "Semicolon", "Quote", "Comma", "Period",
               "Slash"}


def layout():
    """{code: (x, y, width)}: each key's top centre in the keyboard's frame (Blender: x along the rows, y away from the
    typist, metres; the top is at z = 0) and its width in units."""
    out = {}
    for top, row in ROWS:
        x = 0
        for code, width in row:
            if code:
                out[code] = ((x + width / 2 - HOME[0]) * U, (HOME[1] - top - 0.5) * U, width)
            x += width
    return out


def cap_colour(code):
    """Dark letters, digits, punctuation and space bar; lighter modifiers, function and navigation keys; Escape and
    Enter in the accent colour."""
    if code in ("Escape", "Enter"):
        return "keycap_accent"
    if code.startswith(("Key", "Digit")) or code in PUNCTUATION or code == "Space":
        return "keycap"
    return "keycap_mod"


def rounded(name, bm, edges, radius, segments, colour):
    """Mesh `name` from a bmesh solid with the given edges rounded by `radius`."""
    verts = list({v for e in edges for v in e.verts})
    bmesh.ops.bevel(bm, geom=verts + list(edges), offset=radius, segments=segments, affect="EDGES", profile=0.5,
                    clamp_overlap=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material(colour))
    return me


def keycap_mesh(width, colour):
    """The cap of a `width`-unit key: a frustum from its base, (width U - KEY_GAP) x (U - KEY_GAP) at z = -CAP_H, up
    to its top CAP_TAPER smaller on each side at z = 0, centred on the origin. Keys of one size and colour share it."""
    name = f"keycap_{width:g}u_{colour}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    bm = bmesh.new()
    hx, hy = (width * U - KEY_GAP) / 2, (U - KEY_GAP) / 2
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # counter-clockwise seen from above
    base = [bm.verts.new((sx * hx, sy * hy, -CAP_H)) for sx, sy in corners]
    top = [bm.verts.new((sx * (hx - CAP_TAPER), sy * (hy - CAP_TAPER), 0)) for sx, sy in corners]
    bm.faces.new(base[::-1])
    bm.faces.new(top)
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((base[i], base[j], top[j], top[i]))
    top_edges = [e for e in bm.edges if any(v.co.z == 0 for v in e.verts)]  # the base keeps its exact footprint
    return rounded(name, bm, top_edges, CAP_ROUND, 2, colour)


def case_mesh():
    """The slim case in the keyboard's frame: a slab CASE_BORDER beyond the keys, from the desk top up to CAP_CLEAR
    under the caps."""
    x0, x1 = -HOME[0] * U - CASE_BORDER, (BOARD_W - HOME[0]) * U + CASE_BORDER
    y0, y1 = (HOME[1] - BOARD_D) * U - CASE_BORDER, HOME[1] * U + CASE_BORDER
    z0, z1 = DESK_TOP - KEY_TOP, -CAP_H - CAP_CLEAR
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(x1 - x0, y1 - y0, z1 - z0), verts=bm.verts)
    bmesh.ops.translate(bm, vec=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), verts=bm.verts)
    return rounded("keyboard_case", bm, bm.edges, CASE_ROUND, 3, "keyboard_case")


def build_keyboard():
    board = bpy.data.objects.new("keyboard", case_mesh())
    board.location = (0, HOME_ROW_Y, KEY_TOP)
    bpy.context.scene.collection.objects.link(board)
    for code, (x, y, width) in layout().items():
        key = bpy.data.objects.new(code, keycap_mesh(width, cap_colour(code)))
        bpy.context.scene.collection.objects.link(key)
        key.parent = board  # no parent inverse: the location is in the keyboard's frame
        key.location = (x, y, 0)
    return board


def build_screen():
    """The display, one quad in the monitor's front plane facing the typist (-y), its object at the centre. UVs: u
    left to right; Blender's v top to bottom, which the exporter's (u, 1 - v) turns into bottom to top in the GLB."""
    w, h = SCREEN_W / 2, SCREEN_H / 2
    me = bpy.data.meshes.new("Screen")
    me.from_pydata([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)], [], [(0, 1, 2, 3)])  # normal -y
    corner_uv = [(0, 1), (1, 1), (1, 0), (0, 0)]  # bottom-left, bottom-right, top-right, top-left
    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        uv.data[loop.index].uv = corner_uv[loop.vertex_index]
    me.materials.append(screen_material())
    obj = bpy.data.objects.new("Screen", me)
    obj.location = SCREEN_CENTRE
    bpy.context.scene.collection.objects.link(obj)
    return obj


def typing_pose(t):
    strike = lambda n, phase: abs(math.sin(math.pi * (n * t + phase)))
    # Every frequency is an integer number of cycles per loop, so t=0 and t=1 match.
    lean = 0.02 * math.sin(2 * math.pi * 2 * t)
    nod = lean + 0.12 + 0.04 * math.sin(2 * math.pi * 5 * t) - 0.25 * max(0.0, math.sin(2 * math.pi * t)) ** 6
    pitched = lambda a: (turn(UP, FWD, a), turn(FWD, -UP, a))
    limbs = {}
    for side, n, arm_phase, hand_phase in (("left", 9, 0.0, 0.12), ("right", 10, 0.37, 0.49)):
        m = lambda v: avatar.side_vec(side, v)
        wrist = m(WRIST) + Vector((0, 0, 0.04 * strike(n, arm_phase)))
        hand_dir = turn(m(HAND_TIP) - m(WRIST), UP, 0.30 * strike(n, hand_phase))
        limbs[side + "Arm"] = (wrist + avatar.HAND * hand_dir, hand_dir, m(ELBOW_POLE), m(PALM))
        limbs[side + "Leg"] = (m(TOE), avatar.FOOT_DIR, m(KNEE_POLE))
    return {"hips": HIPS,
            "trunk": {"chest": pitched(lean), "neck": pitched(lean), "head": pitched(nod)},
            "limbs": limbs}


def screen_material():
    mat = bpy.data.materials.new("screen")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.55, 0.85, 1.0, 1)
    bsdf.inputs["Emission Color"].default_value = (0.55, 0.85, 1.0, 1)
    bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def build_chair():
    """An office chair: an upholstered seat and curved back on a gas lift and a five-star base with castors."""
    y0 = -0.02
    lay_texture(cushion("ChairSeat", (0, y0, SEAT_TOP - 0.035), (0.47, 0.45, 0.07), photo_material("wool", 0.95)), 0.3)
    back = cushion("ChairBack", (0, 0, 0), (0.44, 0.06, 0.52), photo_material("wool", 0.95))
    for v in back.data.vertices:
        v.co.y += 0.35 * v.co.x ** 2 - 0.25 * v.co.z ** 2  # wraps round the shoulders, and rounds out at the waist
    back.location = (0, -0.275, 0.76)
    back.rotation_euler = (math.radians(6), 0, 0)
    lay_texture(back, 0.3)
    tube("ChairSpine", [(0, -0.10, SEAT_TOP - 0.085), (0, -0.25, SEAT_TOP - 0.075), (0, -0.325, 0.52), (0, -0.33, 0.72)], 0.016, "black")
    soft_box("ChairPlate", (0, y0, SEAT_TOP - 0.085), (0.22, 0.24, 0.03), "black", 0.008)
    cylinder("ChairPost", (0, y0, 0.27), 0.014, 0.24, "chrome")
    cylinder("ChairSleeve", (0, y0, 0.17), 0.025, 0.18, "black")
    cylinder("ChairBase", (0, y0, 0.095), 0.04, 0.05, "black")
    for i in range(5):
        a = 2 * math.pi * (i + 0.25) / 5
        out = Vector((math.cos(a), math.sin(a), 0))
        at = lambda r, z: Vector((0, y0, z)) + r * out
        tube(f"ChairLeg{i}", [at(0.02, 0.095), at(0.15, 0.088), at(0.28, 0.066)], 0.014, "black")
        for s in (-1, 1):
            wheel = cylinder(f"Castor{i}{'LR'[s > 0]}", at(0.285, 0.026) + 0.013 * s * out.cross(UP), 0.026, 0.017, "black")
            wheel.rotation_euler = (math.pi / 2, 0, a)


def build_monitor():
    x, y, z = SCREEN_CENTRE
    soft_box("MonitorBody", (0, 0.80, z), (0.546, 0.03, 0.318), "black", 0.004)
    soft_box("MonitorBulge", (0, 0.822, z - 0.02), (0.30, 0.03, 0.20), "black", 0.012)
    soft_box("MonitorNeck", (0, 0.845, 0.87), (0.055, 0.016, 0.26), "aluminium", 0.005)
    soft_box("MonitorFoot", (0, 0.82, DESK_TOP + 0.005), (0.24, 0.17, 0.010), "aluminium", 0.004)
    build_screen()


def build_props():
    for name, roughness, metallic in (("aluminium", 0.35, 1), ("chrome", 0.12, 1), ("black", 0.45, 0), ("steel", 0.5, 0),
                                      ("mug", 0.18, 0), ("coffee", 0.05, 0), ("keyboard_case", 0.35, 1), ("keycap", 0.55, 0),
                                      ("keycap_mod", 0.55, 0), ("keycap_accent", 0.55, 0)):
        bsdf = material(name).node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value, bsdf.inputs["Metallic"].default_value = roughness, metallic
    lay_texture(slab("Rug", (0, 0.25, 0.004), (2.1, 1.7, 0.008), photo_material("wool", 0.95), 0.003), 0.45)

    # An oak top on a powder-coated steel frame.
    lay_texture(slab("DeskTop", (0, 0.60, DESK_TOP - 0.0125), (1.40, 0.70, 0.025), photo_material("oak", 0.42), 0.004, 0.07), 0.9, turned=True)
    for i, (x, y) in enumerate([(-0.63, 0.31), (0.63, 0.31), (-0.63, 0.89), (0.63, 0.89)]):
        soft_box(f"DeskLeg{i}", (x, y, 0.3575), (0.045, 0.045, 0.715), "steel", 0.004)
    for x in (-0.63, 0.63):
        soft_box(f"DeskRail{x:g}", (x, 0.60, 0.695), (0.04, 0.54, 0.04), "steel", 0.004)
    soft_box("DeskBeam", (0, 0.89, 0.695), (1.22, 0.04, 0.04), "steel", 0.004)

    build_keyboard()
    build_monitor()
    mouse = ellipsoid("Mouse", (0.37, 0.385, DESK_TOP + 0.006), (0.031, 0.055, 0.032), "black")
    for v in mouse.data.vertices:
        v.co.z = max(v.co.z, -0.005)
    mug("Mug", (0.52, 0.56, DESK_TOP + 0.045), "mug", "coffee", -30)
    build_chair()


if __name__ == "__main__":
    avatar.reset_scene()
    build_props()
    shade_contacts(skip=("Screen", "keyboard"))
    avatar.export("desk")
