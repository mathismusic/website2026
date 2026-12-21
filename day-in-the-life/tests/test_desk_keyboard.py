"""The desk's keyboard and monitor screen (blender/scene_desk.py -> desk.glb), checked against a real tenkeyless US
ANSI keyboard: the page presses its keys one by one and draws a code editor onto the screen.
Build first:  blender -b --factory-startup -P blender/scene_desk.py
"""
import numpy as np
import pytest

from gltf_utils import ASSETS, load, nodes_by_name, read_any, source_constants, world_matrices

DESK = source_constants("scene_desk.py")
U = 0.01905   # the standard key pitch (m)
PITCH_TOL = 1e-4
# The 87 keys of an ANSI TKL by KeyboardEvent.code, row by row from the function row to the space bar, left to right.
ROWS = [
    "Escape F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12 PrintScreen ScrollLock Pause",
    "Backquote Digit1 Digit2 Digit3 Digit4 Digit5 Digit6 Digit7 Digit8 Digit9 Digit0 Minus Equal Backspace "
    "Insert Home PageUp",
    "Tab KeyQ KeyW KeyE KeyR KeyT KeyY KeyU KeyI KeyO KeyP BracketLeft BracketRight Backslash Delete End PageDown",
    "CapsLock KeyA KeyS KeyD KeyF KeyG KeyH KeyJ KeyK KeyL Semicolon Quote Enter",
    "ShiftLeft KeyZ KeyX KeyC KeyV KeyB KeyN KeyM Comma Period Slash ShiftRight ArrowUp",
    "ControlLeft MetaLeft AltLeft Space AltRight MetaRight ContextMenu ControlRight ArrowLeft ArrowDown ArrowRight",
]
ROWS = [r.split() for r in ROWS]
CODES = [c for r in ROWS for c in r]
WIDE = {"Backspace": 2, "Tab": 1.5, "Backslash": 1.5, "CapsLock": 1.75, "Enter": 2.25, "ShiftLeft": 2.25,
        "ShiftRight": 2.75, "Space": 6.25,
        **{c: 1.25 for c in "ControlLeft MetaLeft AltLeft AltRight MetaRight ContextMenu ControlRight".split()}}
# Left edges in units from the left edge of the main block (Escape, Backquote, Tab, ... all start there): the row
# stagger, the function-row groups and the navigation cluster 0.25u right of the 15u main block.
LEFT_EDGE = {"Escape": 0, "F1": 2, "F5": 6.5, "F9": 11, "F12": 14, "PrintScreen": 15.25,
             "Backquote": 0, "Digit1": 1, "Backspace": 13, "Insert": 15.25,
             "Tab": 0, "KeyQ": 1.5, "Backslash": 13.5, "Delete": 15.25,
             "CapsLock": 0, "KeyA": 1.75, "Enter": 12.75,
             "ShiftLeft": 0, "KeyZ": 2.25, "ShiftRight": 12.25, "ArrowUp": 16.25,
             "ControlLeft": 0, "Space": 3.75, "ControlRight": 13.75, "ArrowLeft": 15.25}
# Keys that sit side by side (one pitch between neighbouring caps' edges): every row's main block, the function-row
# groups, and the navigation and arrow columns.
NOT_ADJACENT = {("Escape", "F1"), ("F4", "F5"), ("F8", "F9"), ("F12", "PrintScreen"), ("Backspace", "Insert"),
                ("Backslash", "Delete"), ("ShiftRight", "ArrowUp"), ("ControlRight", "ArrowLeft")}


@pytest.fixture(scope="module")
def glb():
    return load("desk")


@pytest.fixture(scope="module")
def world(glb):
    return world_matrices(glb)


def node(g, name):
    return g.nodes[nodes_by_name(g)[name]]


def bounds(g, name):
    """Min and max corner of a node's mesh in its own frame."""
    acc = [g.accessors[p.attributes.POSITION] for p in g.meshes[node(g, name).mesh].primitives]
    return np.min([a.min for a in acc], 0), np.max([a.max for a in acc], 0)


def width_units(g, code):
    lo, hi = bounds(g, code)
    return (hi[0] - lo[0] + DESK["KEY_GAP"]) / U


def top(world, code):
    return world[code][:3, 3]


def left_edge(g, world, code):
    """Left edge of a key's pitch cell in units from the left edge of the main block."""
    cell = lambda c: top(world, c)[0] - width_units(g, c) * U / 2
    return (cell(code) - cell("Backquote")) / U


def untransformed(n):
    return (n.matrix is None and np.allclose(n.rotation or [0, 0, 0, 1], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(n.scale or [1, 1, 1], 1, atol=1e-7))


# ---- the keyboard ---------------------------------------------------------------------------------------------

def test_every_key_is_a_child_of_keyboard(glb):
    """The 87 keys, each its own node named by its KeyboardEvent.code with its own mesh, are the keyboard's children
    (and nothing else is); neither the keys nor the keyboard is rotated or scaled, so a key's local -y is down."""
    names = nodes_by_name(glb)
    board = node(glb, "keyboard")
    assert len(CODES) == len(set(CODES)) == 87
    assert sorted(glb.nodes[c].name for c in board.children) == sorted(CODES)
    assert untransformed(board) and names["keyboard"] in glb.scenes[0].nodes
    for code in CODES:
        assert untransformed(node(glb, code)) and node(glb, code).mesh is not None, code


def test_key_nodes_sit_at_the_cap_top_centre(glb):
    """Each mesh is a keycap whose top centre is the node's origin: centred in x and z, top at y = 0, CAP_H tall,
    its base one pitch per unit less KEY_GAP (an 18 mm square for 1u) and 1u deep."""
    for code in CODES:
        lo, hi = bounds(glb, code)
        assert hi[1] == pytest.approx(0, abs=1e-7) and lo[1] == pytest.approx(-DESK["CAP_H"], abs=1e-6), code
        assert lo[0] == pytest.approx(-hi[0], abs=1e-6) and lo[2] == pytest.approx(-hi[2], abs=1e-6), code
        assert hi[2] - lo[2] == pytest.approx(U - DESK["KEY_GAP"], abs=1e-6), code
        assert width_units(glb, code) == pytest.approx(WIDE.get(code, 1), abs=1e-4), code
    assert bounds(glb, "KeyA")[1][0] * 2 == pytest.approx(0.018, abs=1e-4)
    assert 0.008 <= DESK["CAP_H"] <= 0.012


def test_space_bar_is_6_25_units(glb):
    lo, hi = bounds(glb, "Space")
    assert (hi[0] - lo[0] + DESK["KEY_GAP"]) == pytest.approx(6.25 * U, abs=1e-4)


def test_row_stagger_and_groups(glb, world):
    """ANSI left edges: Q 1.5u in, A 1.75u, Z 2.25u (stagger 0.5u, 0.25u, 0.5u from the 1 key at 1u), the space bar
    at 3.75u, the function keys in groups of four, and the navigation and arrow keys 0.25u right of the main block,
    whose rows all end at 15u."""
    for code, edge in LEFT_EDGE.items():
        assert left_edge(glb, world, code) == pytest.approx(edge, abs=PITCH_TOL / U), code
    for last in ("F12", "Backspace", "Backslash", "Enter", "ShiftRight", "ControlRight"):
        assert left_edge(glb, world, last) + width_units(glb, last) == pytest.approx(15, abs=PITCH_TOL / U), last


def test_pitch_between_neighbours(glb, world):
    """Neighbours in a row are one pitch apart (19.05 mm between 1u keys' centres, half the sum of the widths in
    general); the rows share a depth each, 1u apart, with the function row 1.5u behind the number row."""
    for row in ROWS:
        z = [top(world, c)[2] for c in row]
        assert np.ptp(z) < 1e-7, row[0]
        for a, b in zip(row, row[1:]):
            if (a, b) in NOT_ADJACENT:
                continue
            dx = top(world, b)[0] - top(world, a)[0]
            assert dx == pytest.approx((width_units(glb, a) + width_units(glb, b)) / 2 * U, abs=PITCH_TOL), (a, b)
            if a not in WIDE and b not in WIDE:
                assert dx == pytest.approx(0.01905, abs=PITCH_TOL), (a, b)
    row_z = [top(world, r[0])[2] for r in ROWS]
    np.testing.assert_allclose(np.diff(row_z), [1.5 * U] + [U] * 4, atol=PITCH_TOL)
    for col in (("Insert", "Delete"), ("Home", "End"), ("PageUp", "PageDown"), ("ArrowUp", "ArrowDown")):
        assert top(world, col[0])[0] == pytest.approx(top(world, col[1])[0], abs=1e-7), col


def test_home_row_under_the_typist(glb, world):
    """F and J are on the home row 3u (57.15 mm) apart, midway on the typist's centre line (x = 0), HOME_ROW_Y in
    front of the chair, at the key-top height the typing pose expects."""
    f, j = top(world, "KeyF"), top(world, "KeyJ")
    assert f[2] == pytest.approx(top(world, "KeyA")[2], abs=1e-7) and f[2] == pytest.approx(j[2], abs=1e-7)
    assert j[0] - f[0] == pytest.approx(3 * U, abs=PITCH_TOL)
    np.testing.assert_allclose((f + j) / 2, [0, DESK["KEY_TOP"], -DESK["HOME_ROW_Y"]], atol=1e-6)
    np.testing.assert_allclose(node(glb, "keyboard").translation, [0, DESK["KEY_TOP"], -DESK["HOME_ROW_Y"]], atol=1e-6)


def test_key_tops_level(world):
    """Every key top is on one level plane at KEY_TOP (no typing angle)."""
    heights = np.array([top(world, c)[1] for c in CODES])
    assert np.abs(heights - DESK["KEY_TOP"]).max() < 1e-6


def test_typist_faces_the_keyboard(world):
    """GLB frame: the typist (on the chair, +z) looks along -z; the rows run left to right along +x (Escape left of
    F12), the function row is furthest away and the space bar nearest."""
    assert top(world, "Escape")[0] < top(world, "F12")[0] and top(world, "KeyA")[0] < top(world, "KeyL")[0]
    z = [top(world, r[0])[2] for r in ROWS]
    assert all(a < b for a, b in zip(z, z[1:]))
    assert world["ChairSeat"][2, 3] > top(world, "Space")[2]


def test_case_on_the_desk_under_the_caps(glb, world):
    """The case (the keyboard node's own mesh) stands on the desk top, stays under the caps' bases and reaches
    beyond every key."""
    case_lo, case_hi = bounds(glb, "keyboard")
    board = world["keyboard"][:3, 3]
    desk_top = world["DeskTop"][1, 3] + bounds(glb, "DeskTop")[1][1]
    assert board[1] + case_lo[1] == pytest.approx(desk_top, abs=1e-6)
    assert board[1] + case_hi[1] < DESK["KEY_TOP"] - DESK["CAP_H"]
    for code in CODES:
        lo, hi = bounds(glb, code)
        p = top(world, code) - board
        assert case_lo[0] < p[0] + lo[0] and p[0] + hi[0] < case_hi[0], code
        assert case_lo[2] < p[2] + lo[2] and p[2] + hi[2] < case_hi[2], code


def test_cap_colours(glb):
    """Escape and Enter share the accent; letters, digits, punctuation and the space bar share one cap colour, darker
    than the one the modifiers, function and navigation keys share."""
    mat = lambda code: glb.materials[glb.meshes[node(glb, code).mesh].primitives[0].material]
    accent = {c for c in CODES if mat(c).name == mat("Escape").name}
    assert accent == {"Escape", "Enter"}
    assert len({mat(c).name for c in ("KeyA", "Digit5", "Space", "Comma")}) == 1
    assert len({mat(c).name for c in ("ShiftLeft", "Tab", "F1", "ArrowUp", "Insert")}) == 1
    lum = lambda code: np.mean(mat(code).pbrMetallicRoughness.baseColorFactor[:3])
    assert lum("KeyA") < lum("ShiftLeft")


# ---- the screen -----------------------------------------------------------------------------------------------

def test_screen_is_a_rectangle_facing_the_typist(glb, world):
    """One quad, 16:9, SCREEN_W x SCREEN_H, in a plane of constant z, facing +z (normals and winding) just in front
    of the monitor body and inside its outline; material 'screen'."""
    prims = glb.meshes[node(glb, "Screen").mesh].primitives
    assert len(prims) == 1 and glb.materials[prims[0].material].name == "screen"
    pos = read_any(glb, prims[0].attributes.POSITION)
    assert len(pos) == 4 and np.ptp(pos[:, 2]) < 1e-7
    xs, ys = np.unique(pos[:, 0].round(6)), np.unique(pos[:, 1].round(6))
    assert len(xs) == 2 and len(ys) == 2
    w, h = xs[1] - xs[0], ys[1] - ys[0]
    assert (w, h) == (pytest.approx(DESK["SCREEN_W"], abs=1e-6), pytest.approx(DESK["SCREEN_H"], abs=1e-6))
    assert w / h == pytest.approx(16 / 9, abs=1e-4)
    np.testing.assert_allclose(read_any(glb, prims[0].attributes.NORMAL), [[0, 0, 1]] * 4, atol=1e-6)
    tri = read_any(glb, prims[0].indices).reshape(-1, 3)
    for a, b, c in pos[tri]:
        assert np.cross(b - a, c - a)[2] > 0
    centre = world["Screen"][:3, 3]
    body = world["MonitorBody"][:3, 3]
    blo, bhi = bounds(glb, "MonitorBody")
    assert 0 < centre[2] - (body[2] + bhi[2]) < 0.005  # just in front of its front face
    assert body[0] + blo[0] < centre[0] - w / 2 and centre[0] + w / 2 < body[0] + bhi[0]
    assert body[1] + blo[1] < centre[1] - h / 2 and centre[1] + h / 2 < body[1] + bhi[1]


def test_screen_uvs_span_the_rectangle(glb):
    """TEXCOORD_0 (the GLB's own values, as three.js reads them) is u = 0..1 left to right and v = 0..1 bottom to top,
    linear across the rectangle: upright for a CanvasTexture with three's default flipY."""
    prim = glb.meshes[node(glb, "Screen").mesh].primitives[0]
    pos, uv = read_any(glb, prim.attributes.POSITION), read_any(glb, prim.attributes.TEXCOORD_0)
    lo, hi = pos.min(0), pos.max(0)
    np.testing.assert_allclose(uv[:, 0], (pos[:, 0] - lo[0]) / (hi[0] - lo[0]), atol=1e-6)
    np.testing.assert_allclose(uv[:, 1], (pos[:, 1] - lo[1]) / (hi[1] - lo[1]), atol=1e-6)
    assert uv.min() == 0 and uv.max() == 1


def test_web_size():
    assert (ASSETS / "desk.glb").stat().st_size < 200e3
