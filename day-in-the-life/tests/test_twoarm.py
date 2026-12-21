"""The two-arm cell: the replay (tools/export_twoarm_demo.py) and the model (blender/scene_twoarm.py), checked against
the source data (robot_source/two_arm_ragger, README sections 3-5).
Build first:  blender -b --factory-startup -P blender/scene_twoarm.py   and   python tools/export_twoarm_demo.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import load, nodes_by_name

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import export_twoarm_demo as exporter  # noqa: E402
from export_robot_demo import zup_to_yup  # noqa: E402

S45 = np.sqrt(0.5)
FIXED = {  # README sections 3-4, Z-up [x y z qx qy qz qw]: the table, and the arm bases turned +-90 deg about z
    "table_object/box": [0, 0, 0.38, 0, 0, 0, 1],
    "arm0/iiwa7_base_link": [-1.1, 0, 0, 0, 0, S45, S45],
    "arm1/iiwa7_base_link": [1.1, 0, 0, 0, 0, -S45, S45],
}
HAND = ["iiwa7_link_7"] + [f"{f}_link_{j}" for f in ("index", "middle", "ring", "thumb") for j in range(4)]  # palm + fingers
STATIC = ["FloorMat", "TableFrame"]  # the only nodes that are not replayed bodies
CONTACT = 0.005  # a hand vertex within 5 mm of the stick's surface counts as touching (the meshes are decimated at 1.5 mm)
G = 9.81


def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_zup(v):
    """Y-up -> Z-up: (x, y, z) -> (x, -z, y), the inverse of the exporter's axis map."""
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


def runs(mask):
    """(first, last) frame of every run of True in mask."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


@pytest.fixture(scope="module")
def z():
    return np.load(exporter.SRC / "two_arm_ragger_s0_ep60000.npz")


@pytest.fixture(scope="module")
def raw(z):
    """The replayed rows as logged (Z-up)."""
    return z["poses"][exporter.rows(z)].astype(np.float64)


@pytest.fixture(scope="module")
def demo():
    d = json.loads((ROOT / "web" / "assets" / "twoarm_demo.json").read_text())
    d["P"] = np.array(d["poses"]).reshape(d["frames"], len(d["bodies"]), 7)
    return d


@pytest.fixture(scope="module")
def scene():
    return json.loads((exporter.SRC / "scene_meshes.json").read_text())


@pytest.fixture(scope="module")
def glb():
    return load("twoarm")


def prim_mesh(g, prim):
    """A primitive's vertices (glTF Y-up) and triangles (as vertex triples)."""
    blob = g.binary_blob()
    a, ia = g.accessors[prim.attributes.POSITION], g.accessors[prim.indices]
    v, iv = g.bufferViews[a.bufferView], g.bufferViews[ia.bufferView]
    p = np.frombuffer(blob[v.byteOffset + (a.byteOffset or 0):][: a.count * 12], np.float32).reshape(-1, 3)
    dtype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[ia.componentType]
    i = np.frombuffer(blob[iv.byteOffset + (ia.byteOffset or 0):][: ia.count * np.dtype(dtype).itemsize], dtype)
    return p, p[i.reshape(-1, 3)]


def glb_mesh(g, name):
    """A node's vertices (glTF Y-up) and triangles (as vertex triples), over all its primitives."""
    meshes = [prim_mesh(g, prim) for prim in g.meshes[g.nodes[nodes_by_name(g)[name]].mesh].primitives]
    return np.concatenate([v for v, _ in meshes]), np.concatenate([t for _, t in meshes])


def hand_gaps(g, bodies, P):
    """Per frame and arm, the signed distance [m] from the arm's hand meshes (palm and fingers, placed by the poses P as
    the page places them) to the stick's box (its GLB mesh, a box centred on its frame); negative = overlapping."""
    half = glb_mesh(g, "object__object")[0].max(0)
    stick = P[:, bodies.index("object__object")]
    parts = [[(bodies.index(f"arm{a}__{p}"), glb_mesh(g, f"arm{a}__{p}")[0]) for p in HAND] for a in (0, 1)]
    gaps = np.zeros((len(P), 2))
    for k, pose in enumerate(P):
        to_stick = rot(stick[k, 3:])
        for a in (0, 1):
            pts = np.concatenate([v @ rot(pose[b, 3:]).T + pose[b, :3] for b, v in parts[a]])
            out = np.abs((pts - stick[k, :3]) @ to_stick) - half  # per axis, beyond the box's faces
            gaps[k, a] = (np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(1), 0)).min()
    return gaps


@pytest.fixture(scope="module")
def gaps(glb, demo):
    return hand_gaps(glb, demo["bodies"], demo["P"])


def test_demo_file(demo, raw, z):
    """30 Hz: every 2nd row of the featured episode, from its first row to its done row; all 51 bodies under their GLB
    node names; unit quaternions after the 5-decimal rounding; per-frame successes and the passes; no transit."""
    s, n = int(z["ep_start"][2]), int(z["ep_len"][2])
    assert int(z["featured"][0]) == 2 and n == 1763
    assert demo["frames"] == len(demo["poses"]) == len(raw) == 882 == (n + 1) // 2
    assert all(len(f) == 51 * 7 for f in demo["poses"])
    assert list(exporter.rows(z)) == list(range(s, s + n, 2)) and z["done"][s + 2 * 881]  # the last frame is the done row
    assert demo["fps"] == pytest.approx(1 / (2 * float(z["dt"])), rel=1e-12) and demo["fps"] == pytest.approx(29.994, abs=1e-3)
    assert demo["bodies"] == [str(b).replace("/", "__") for b in z["body_names"]]
    assert "arm0__iiwa7_link_7" in demo["bodies"] and "object__object" in demo["bodies"] and "/" not in "".join(demo["bodies"])
    assert np.abs(np.linalg.norm(demo["P"][..., 3:], axis=2) - 1).max() < 1e-4
    assert len(demo["successes"]) == demo["frames"] and all(isinstance(p, int) for p in demo["passes"])
    assert "transit" not in demo


def test_y_up_is_a_rigid_turn_of_the_log(demo, raw):
    """Every frame is the log turned by the same proper rotation: all distances between bodies are kept, and mapping back
    (x, y, z) -> (x, -z, y) returns the logged poses within the 5-decimal rounding."""
    P = demo["P"]
    pairwise = lambda x: np.linalg.norm(x[:, :, None] - x[:, None, :], axis=-1)  # noqa: E731
    assert np.abs(pairwise(P[..., :3]) - pairwise(raw[..., :3])).max() < 2e-5
    assert np.abs(to_zup(P[..., :3]) - raw[..., :3]).max() < 6e-6
    assert np.abs(to_zup(P[..., 3:6]) - raw[..., 3:6]).max() < 6e-6 and np.abs(P[..., 6] - raw[..., 6]).max() < 6e-6


def test_table_and_bases_are_fixed_at_the_readme_poses(demo, raw):
    """On every frame the table is at (0, 0, 0.38) and the arm bases at (-1.1, 0, 0) and (+1.1, 0, 0), turned +90 and -90
    deg about the vertical (README), here in the page's Y-up frame. Test of the test: the un-converted (Z-up) log fails."""
    for body, pose in FIXED.items():
        b = demo["bodies"].index(exporter.node_name(body))
        want = zup_to_yup(np.array(pose, float))
        assert np.abs(demo["P"][:, b] - want).max() < 1e-5, body
        assert np.abs(raw[:, b] - want).max() > 0.3, body  # the Z-up log is not the Y-up pose


def test_bodies_are_nodes_at_the_origin(glb, demo):
    """The page sets each body's pose directly, so every replayed body (the table included) is a root node with a mesh
    and no transform of its own; the floor mat and the table's legs are the only other nodes, also at the identity."""
    names, roots = nodes_by_name(glb), set(glb.scenes[0].nodes)
    assert sorted(names) == sorted(demo["bodies"] + STATIC)
    for name in names:
        node = glb.nodes[names[name]]
        assert names[name] in roots and not node.translation and not node.rotation and not node.scale, name
        assert node.mesh is not None and not node.children, name


def sim_meshes(scene):
    """scene_meshes.json decoded per replayed body: [(vertices, triangles)] in the body's frame (Z-up). The table's
    "static" mesh is in the env frame: moved into its body frame (its pose is a pure translation)."""
    entries = {}
    for m in scene["meshes"]:
        p = np.frombuffer(base64.b64decode(m["mesh"]["p"]), "<i2").reshape(-1, 3) * scene["mesh_q"]
        i = np.frombuffer(base64.b64decode(m["mesh"]["i"]), "<u4").reshape(-1, 3)
        body = "table_object/box" if m["body"] == "static" else m["body"]
        entries.setdefault(body, []).append((p - (FIXED[body][:3] if m["body"] == "static" else 0), i))
    return entries


def yup_bounds(p):
    """Bounds of Z-up points after the axis map (x, y, z) -> (x, z, -y)."""
    lo, hi = p.min(0), p.max(0)
    return np.array([lo[0], lo[2], -hi[1]]), np.array([hi[0], hi[2], -lo[1]])


def test_body_meshes_are_the_sim_meshes(glb, scene):
    """Each body's mesh spans its scene_meshes.json entries, turned Y-up, within 0.1 mm, and keeps every distinct
    triangle. Test of the test: the un-mapped (Z-up) bounds do not match, e.g. the stick's y and z extents swap."""
    names = nodes_by_name(glb)
    entries = sim_meshes(scene)
    assert sorted(exporter.node_name(b) for b in entries) == sorted(n for n in names if n not in STATIC)
    for body, parts in entries.items():
        p = np.concatenate([q[np.unique(i)] for q, i in parts])  # the vertices triangles use
        lo, hi = yup_bounds(p)
        prims = glb.meshes[glb.nodes[names[exporter.node_name(body)]].mesh].primitives
        acc = [glb.accessors[prim.attributes.POSITION] for prim in prims]
        got_lo, got_hi = np.min([a.min for a in acc], 0), np.max([a.max for a in acc], 0)
        assert np.abs(got_lo - lo).max() < 1e-4 and np.abs(got_hi - hi).max() < 1e-4, body
        distinct = sum(len(np.unique(np.sort(i, axis=1), axis=0)) for _, i in parts)
        assert sum(glb.accessors[prim.indices].count // 3 for prim in prims) == distinct, body
        if body == "object/object":
            assert np.allclose(got_hi, [0.1, 0.025, 0.01875], atol=1e-6)  # 0.200 x 0.050 x 0.0375 m, Y-up
            assert np.abs(got_hi - p.max(0)).max() > 0.006  # Z-up bounds would be wrong


def test_materials(glb, scene):
    """The sim's URDF colours, as linear PBR: KUKA orange (clear-coated) links 1-6, grey base and wrist, the dark Allegro
    hand on its aluminium mount, green touch-sensor tips; the walnut table. The stick keeps the sim's six face colours,
    each on the same face as in scene_meshes.json, opaque; the goal is the same mesh and face colours, see-through.
    Test of the test: without the axis map the GLB faces match none of the sim's faces."""
    names = nodes_by_name(glb)

    def mats(node):
        return [glb.materials[p.material] for p in glb.meshes[glb.nodes[names[node]].mesh].primitives]

    def srgb_to_linear(c):
        c = np.asarray(c, float)
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    orange = srgb_to_linear([1.0, 0.423529411765, 0.0392156862745])
    for a in (0, 1):
        assert [m.name for m in mats(f"arm{a}__iiwa7_base_link")] == ["kuka_grey"]
        assert all([m.name for m in mats(f"arm{a}__iiwa7_link_{i}")] == ["kuka_orange"] for i in range(1, 7))
        assert sorted(m.name for m in mats(f"arm{a}__iiwa7_link_7")) == ["allegro_dark", "allegro_mount", "kuka_grey"]
        for f in ("index", "middle", "ring", "thumb"):
            assert [[m.name for m in mats(f"arm{a}__{f}_link_{j}")] for j in range(4)] == [["allegro_dark"]] * 3 + [["fingertip"]]
    by_name = {m.name: m for m in glb.materials}
    assert np.allclose(by_name["kuka_orange"].pbrMetallicRoughness.baseColorFactor[:3], orange, atol=1e-3)
    assert by_name["kuka_orange"].extensions["KHR_materials_clearcoat"]["clearcoatFactor"] == 1
    assert np.allclose(by_name["kuka_grey"].pbrMetallicRoughness.baseColorFactor[:3], srgb_to_linear([0.4] * 3), atol=1e-3)
    assert np.allclose(by_name["allegro_dark"].pbrMetallicRoughness.baseColorFactor[:3], srgb_to_linear([0.2] * 3), atol=1e-3)
    assert np.allclose(by_name["fingertip"].pbrMetallicRoughness.baseColorFactor[:3], srgb_to_linear([0, 0.5, 0]), atol=1e-3)

    corners = lambda p: frozenset(map(tuple, np.round(np.asarray(p, float), 5).tolist()))  # noqa: E731  # a face's 4 corners, Z-up
    faces = {}
    for m in scene["meshes"]:
        if m["body"] == "object/object":
            p, i = sim_meshes({"mesh_q": scene["mesh_q"], "meshes": [m]})["object/object"][0]
            faces[corners(p[np.unique(i)])] = tuple(m["color"])
    assert len(faces) == 6 and set(faces.values()) == {(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 1, 1)}
    for node, alpha in (("object__object", 1.0), ("goal_object__object", 0.3)):
        prims = glb.meshes[glb.nodes[names[node]].mesh].primitives
        colours = []
        for prim in prims:
            m, (v, _) = glb.materials[prim.material], prim_mesh(glb, prim)
            assert m.pbrMetallicRoughness.baseColorFactor[3] == pytest.approx(alpha), (node, m.name)
            assert (m.alphaMode == "BLEND") == (alpha < 1), (node, m.name)
            assert faces[corners(to_zup(v))] == tuple(m.pbrMetallicRoughness.baseColorFactor[:3]), (node, m.name)
            assert corners(v) not in faces  # Z-up vertices would not be a sim face
            colours.append(tuple(m.pbrMetallicRoughness.baseColorFactor[:3]))
        assert sorted(colours) == sorted(faces.values()), node
    (s_v, s_t), (g_v, g_t) = glb_mesh(glb, "object__object"), glb_mesh(glb, "goal_object__object")
    assert np.array_equal(s_v, g_v) and np.array_equal(s_t, g_t)
    assert mats("table_object__box")[0].pbrMetallicRoughness.baseColorTexture is not None


def test_floor_mat_under_the_cell(glb, demo):
    """The arm bases stand on the floor (z = 0, no bench): each base mesh, placed by its replay pose, reaches down to
    z = 0; the 8 mm floor mat lies on the floor and spans the table and both bases' footprints."""
    B, P = demo["bodies"], demo["P"]
    mat = to_zup(glb_mesh(glb, "FloorMat")[0])
    assert abs(mat[:, 2].min()) < 1e-4 and abs(mat[:, 2].max() - 0.008) < 1e-4
    placed = []
    for name in ("arm0__iiwa7_base_link", "arm1__iiwa7_base_link", "table_object__box"):
        pose = P[0, B.index(name)]
        placed.append(to_zup(glb_mesh(glb, name)[0] @ rot(pose[3:]).T + pose[:3]))
    for base in placed[:2]:
        assert abs(base[:, 2].min()) < 1e-4
    everything = np.concatenate(placed)
    assert (mat[:, :2].min(0) < everything[:, :2].min(0) - 0.3).all() and (mat[:, :2].max(0) > everything[:, :2].max(0) + 0.3).all()


def test_table_legs_reach_the_floor(glb, demo):
    """The sim's table floats (underside z = 0.23): the added legs and apron (static, at the identity) run from the
    floor (z = 0) up to the table's underside, as placed by its replay pose, within its footprint, with a leg reaching
    the floor under each of its four corners."""
    pose = demo["P"][0, demo["bodies"].index("table_object__box")]
    table = to_zup(glb_mesh(glb, "table_object__box")[0] @ rot(pose[3:]).T + pose[:3])
    frame = to_zup(glb_mesh(glb, "TableFrame")[0])
    assert abs(table[:, 2].min() - 0.23) < 1e-4
    assert abs(frame[:, 2].min()) < 1e-4 and abs(frame[:, 2].max() - table[:, 2].min()) < 1e-4
    assert (frame[:, :2] >= table[:, :2].min(0)).all() and (frame[:, :2] <= table[:, :2].max(0)).all()
    feet = frame[frame[:, 2] < 1e-3, :2]
    for sx in (-1, 1):
        for sy in (-1, 1):
            assert ((feet[:, 0] * sx > 0.4) & (feet[:, 1] * sy > 0.08)).any(), (sx, sy)  # near (+-0.48, +-0.13)


def test_stick_is_held_or_tossed(glb, demo, raw, gaps):
    """End-to-end (GLB meshes + replay poses + axis map): the stick is in a hand (some palm or finger vertex within 5 mm
    of its surface) on >= 75 % of frames. Every other frame after the first grasp belongs to a short toss: a run of at
    most 10 frames (1/3 s) in which the stick flies freely: its height is a parabola with gravity along the page's -y
    (median over the tosses of >= 4 frames). Tests of the test: the stick replayed 0.1 s late against the hands is in a
    hand on < 50 % of frames; the un-converted (Z-up) log shows no gravity along y. (Contact alone does not catch the
    Z-up log: with every body turned the same wrong way inside its own frame, the small finger links still touch.)"""
    B, P = demo["bodies"], demo["P"]
    stick = B.index("object__object")
    held = gaps.min(1) <= CONTACT
    assert held.mean() >= 0.75, held.mean()
    first = int(np.argmax(held))
    assert first <= 12  # the stick starts on the table; a hand reaches it within 0.4 s
    flights = [(a, b) for a, b in runs(~held) if a > first]
    assert max(b - a + 1 for a, b in flights) <= 10
    t = np.arange(demo["frames"]) / demo["fps"]

    def gravity(height):
        return np.median([2 * np.polyfit(t[a:b + 1], height[a:b + 1], 2)[0] for a, b in flights if b - a + 1 >= 4])

    assert sum(b - a + 1 >= 4 for a, b in flights) >= 20 and abs(gravity(P[:, stick, 1]) + G) < 0.05 * G
    late = P.copy()
    late[:, stick] = np.roll(P[:, stick], 3, axis=0)
    assert (hand_gaps(glb, B, late).min(1) <= CONTACT).mean() < 0.5
    assert abs(gravity(raw[:, stick, 1]) + G) > 0.5 * G


def test_passes_alternate_between_the_hands(demo, gaps):
    """passes = the frames where the stick's x changes sign (31 in this episode, README section 1). Across each pass the
    hand nearest the stick switches: the last hand touching it before the pass differs from the first hand touching it
    after, and that one is the arm on the stick's new side (arm0 at x = -1.1, arm1 at x = +1.1)."""
    x = demo["P"][:, demo["bodies"].index("object__object"), 0]
    assert demo["passes"] == (np.flatnonzero((x[1:] > 0) != (x[:-1] > 0)) + 1).tolist() and len(demo["passes"]) == 31
    held = gaps.min(1) <= CONTACT
    nearest = gaps.argmin(1)
    for p in demo["passes"]:
        before = np.flatnonzero(held[:p])[-1]
        after = p + np.flatnonzero(held[p:])[0]
        assert nearest[before] != nearest[after] == int(x[p] > 0), (p, before, after)


def test_successes_survive_downsampling(demo, z):
    """successes is the log's counter on the kept rows: it climbs 0 -> 50 one success at a time (no success is lost
    between kept rows) and ends at the episode's 50."""
    r = exporter.rows(z)
    s = np.array(demo["successes"])
    assert s.tolist() == z["successes"][r].tolist()
    assert s[0] == 0 and s[-1] == 50 == int(z["ep_successes"][2])
    assert set(np.diff(s)) == {0, 1} and (np.diff(s) == 1).sum() == 50 == z["goal_reset"][r[0]:r[-1] + 1].sum()
