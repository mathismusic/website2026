"""The pour cell: the replay (tools/export_pour_demo.py), the model (blender/scene_pour.py) and the water fields web/pour.js
draws, checked against the source data (robot_source/pour, README sections 3-6).
Build first:  blender -b --factory-startup -P blender/scene_pour.py   and   python tools/export_pour_demo.py
"""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import load, nodes_by_name

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import export_pour_demo as exporter  # noqa: E402

STAND = ["Pedestals", "TableFrame", "FloorMat"]


def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_zup(v):
    """Y-up -> Z-up: (x, y, z) -> (x, -z, y), the inverse of the exporter's axis map."""
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


def distance_to_triangles(p, tri):
    """Smallest distance from any of the points p (n, 3) to any of the triangles tri (m, 3, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-15)[:, None]
    h = ((p[:, None] - a) * n).sum(-1)  # height above each triangle's plane
    foot = p[:, None] - h[..., None] * n
    inside = area > 1e-12
    for u, v in ((a, b), (b, c), (c, a)):
        inside = inside & ((np.cross(v - u, foot - u) * n).sum(-1) >= 0)
    best = np.where(inside, np.abs(h), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):  # otherwise the nearest edge
        e = v - u
        t = np.clip(((p[:, None] - u) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-15), 0, 1)
        best = np.minimum(best, np.linalg.norm(p[:, None] - u - t[..., None] * e, axis=-1))
    return best.min()


@pytest.fixture(scope="module")
def raw():
    """The featured episode as logged (Z-up)."""
    z = np.load(exporter.SRC / "pour_rollouts.npz")
    r = exporter.episode(z)
    return {k: z[k][r] for k in ("poses", "water", "level", "jet_p0", "jet_v0", "jet_q", "jet_t")} | {"z": z}


@pytest.fixture(scope="module")
def demo():
    d = json.loads((ROOT / "web" / "assets" / "pour_demo.json").read_text())
    d["P"] = np.array(d["poses"]).reshape(d["frames"], len(d["bodies"]), 7)
    for k in ("water_ml", "level", "jet_t", "jet_p0", "jet_v0", "jet_r"):
        d[k] = np.array(d[k])
    return d


@pytest.fixture(scope="module")
def scene():
    return json.loads((exporter.SRC / "scene_meshes.json").read_text())


@pytest.fixture(scope="module")
def glb():
    return load("pour")


def glb_mesh(g, name):
    """A node's vertices (glTF Y-up) and triangles (as vertex triples), over all its primitives."""
    blob, verts, tris = g.binary_blob(), [], []
    for prim in g.meshes[g.nodes[nodes_by_name(g)[name]].mesh].primitives:
        a, ia = g.accessors[prim.attributes.POSITION], g.accessors[prim.indices]
        v, iv = g.bufferViews[a.bufferView], g.bufferViews[ia.bufferView]
        p = np.frombuffer(blob[v.byteOffset + (a.byteOffset or 0):][: a.count * 12], np.float32).reshape(-1, 3)
        dtype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[ia.componentType]
        i = np.frombuffer(blob[iv.byteOffset + (ia.byteOffset or 0):][: ia.count * np.dtype(dtype).itemsize], dtype)
        verts.append(p)
        tris.append(p[i.reshape(-1, 3)])
    return np.concatenate(verts), np.concatenate(tris)


def posed(g, name, pose):
    """A body's triangles placed by a Y-up replay pose, as the page does."""
    return glb_mesh(g, name)[1] @ rot(pose[3:]).T + pose[:3]


def test_demo_file(demo, raw, scene):
    n = demo["frames"]
    assert demo["fps"] == pytest.approx(20.0) and n == len(raw["poses"]) == 185 == len(demo["poses"])  # 9.2 s
    assert demo["bodies"] == [str(b) for b in raw["z"]["body_names"]]
    assert np.abs(np.linalg.norm(demo["P"][..., 3:], axis=2) - 1).max() < 1e-4  # unit quaternions after rounding
    for k, shape in (("water_ml", (n, 2)), ("level", (n, 2)), ("jet_t", (n,)), ("jet_p0", (n, 3)), ("jet_v0", (n, 3)), ("jet_r", (n,))):
        assert demo[k].shape == shape, k
    assert demo["vessels"] == [{"body": k, **scene["vessels"][k]} for k in ("beaker", "tube")] and demo["g"] == 9.81
    on = demo["jet_t"] > 0
    assert on.sum() == 47 and np.all(np.diff(np.flatnonzero(on)) == 1)  # one pour, 6.45 to 8.75 s
    assert np.all((demo["jet_r"][on] >= 0.0012) & (demo["jet_r"][on] <= 0.005))
    assert not demo["jet_p0"][~on].any() and not demo["jet_v0"][~on].any() and not demo["jet_r"][~on].any()


def test_y_up_is_a_rigid_turn_of_the_log(demo, raw):
    """Every frame is the log turned by the same proper rotation: all distances between bodies are kept, and
    mapping back (x, y, z) -> (x, -z, y) returns the logged poses and jet within the 5-decimal rounding."""
    P, Z = demo["P"], raw["poses"]
    pairwise = lambda x: np.linalg.norm(x[:, :, None] - x[:, None, :], axis=-1)  # noqa: E731
    assert np.abs(pairwise(P[..., :3]) - pairwise(Z[..., :3])).max() < 2e-5
    assert np.abs(to_zup(P[..., :3]) - Z[..., :3]).max() < 6e-6
    assert np.abs(to_zup(P[..., 3:6]) - Z[..., 3:6]).max() < 6e-6 and np.abs(P[..., 6] - Z[..., 6]).max() < 6e-6
    on = demo["jet_t"] > 0
    for k in ("jet_p0", "jet_v0"):
        assert np.abs(to_zup(demo[k][on]) - raw[k][on]).max() < 6e-6
    assert np.abs(demo["level"] - raw["level"]).max() < 6e-6 and np.abs(demo["jet_t"][on] - raw["jet_t"][on]).max() < 6e-6


def test_bodies_are_nodes_at_the_origin(glb, demo):
    """The page sets each body's pose directly (and pour.js reads the vessels' positions in the cell's frame),
    so every body is a root node with no transform of its own; the table and the stand sit at the identity."""
    names, roots = nodes_by_name(glb), set(glb.scenes[0].nodes)
    for name in demo["bodies"] + ["static"] + STAND:
        node = glb.nodes[names[name]]
        assert names[name] in roots and not node.translation and not node.rotation and not node.scale, name
        assert (node.mesh is None) == (name == "fr3_link8"), name  # the flange has no visual mesh


def test_body_meshes_are_the_sim_meshes(glb, scene):
    """Each body's mesh spans its scene_meshes.json entries, turned Y-up (x, z, -y), within 0.1 mm; and every
    distinct triangle is there (Blender drops only the decimation's repeated ones)."""
    entries = {}
    for m in scene["meshes"]:
        p = np.frombuffer(base64.b64decode(m["mesh"]["p"]), "<i2").reshape(-1, 3) * scene["mesh_q"]
        i = np.frombuffer(base64.b64decode(m["mesh"]["i"]), "<u4").reshape(-1, 3)
        entries.setdefault(m["body"].split("/")[-1], []).append((p, i))
    for body, parts in entries.items():
        p = np.concatenate([q[np.unique(i)] for q, i in parts])  # the vertices triangles use
        lo, hi = p.min(0), p.max(0)
        lo, hi = np.array([lo[0], lo[2], -hi[1]]), np.array([hi[0], hi[2], -lo[1]])
        prims = glb.meshes[glb.nodes[nodes_by_name(glb)[body]].mesh].primitives
        acc = [glb.accessors[prim.attributes.POSITION] for prim in prims]
        assert np.abs(np.min([a.min for a in acc], 0) - lo).max() < 1e-4, body
        assert np.abs(np.max([a.max for a in acc], 0) - hi).max() < 1e-4, body
        distinct = sum(len(np.unique(np.sort(i, axis=1), axis=0)) for _, i in parts)
        assert sum(glb.accessors[prim.indices].count // 3 for prim in prims) == distinct, body


def test_materials(glb):
    """Glass vessels (see-through, so the water shows); the Panda orange and clear-coated with a black hand and
    fingers, the FR3 Illinois blue (#13294B) with dark grey ones; the walnut table."""
    names = nodes_by_name(glb)

    def mats(body):
        return [glb.materials[p.material] for p in glb.meshes[glb.nodes[names[body]].mesh].primitives]

    for vessel in ("beaker", "tube"):
        (m,) = mats(vessel)
        assert m.alphaMode == "BLEND" and m.pbrMetallicRoughness.baseColorFactor[3] <= 0.3
        assert m.pbrMetallicRoughness.roughnessFactor <= 0.1
    for arm, shell in (("panda", "panda_orange"), ("fr3", "fr3_blue")):
        assert all(mats(f"{arm}_link{i}")[0].name == shell for i in range(8))
        for part in ("hand", "leftfinger", "rightfinger"):  # the hand also carries the wrist camera's grey box
            for m in mats(f"{arm}_{part}"):
                assert m.name == "d405" or max(m.pbrMetallicRoughness.baseColorFactor[:3]) < 0.1, (arm, part, m.name)
    assert next(m for m in glb.materials if m.name == "panda_orange").extensions["KHR_materials_clearcoat"]["clearcoatFactor"] == 1
    blue = next(m for m in glb.materials if m.name == "fr3_blue").pbrMetallicRoughness.baseColorFactor[:3]
    assert np.allclose(blue, (0.0065, 0.0222, 0.0704), atol=1e-4)  # Illinois Blue #13294B in linear
    assert mats("static")[0].pbrMetallicRoughness.baseColorTexture is not None


def test_fingers_hold_the_vessels(glb, demo):
    """End-to-end check of the meshes, the replay poses and the axis map: each vessel stays fixed in its hand's
    frame (held) for the whole episode, and on those frames both finger meshes, placed as the page places
    them, touch the vessel mesh (closest finger vertex within 2 mm of a vessel triangle). The Panda pinches
    the beaker's handle, the FR3 grips the tube's wall."""
    B, P = demo["bodies"], demo["P"]
    for vessel, arm in (("beaker", "panda"), ("tube", "fr3")):
        hand, v = P[:, B.index(f"{arm}_hand")], P[:, B.index(vessel)]
        in_hand = np.array([rot(h[3:]).T @ (x[:3] - h[:3]) for h, x in zip(hand, v)])
        held = np.flatnonzero(np.linalg.norm(in_hand - np.median(in_hand, axis=0), axis=1) < 0.001)
        assert len(held) == demo["frames"], vessel
        for k in held[::10]:
            tris = posed(glb, vessel, v[k])
            for finger in ("leftfinger", "rightfinger"):
                pose = P[k, B.index(f"{arm}_{finger}")]
                pts = glb_mesh(glb, f"{arm}_{finger}")[0] @ rot(pose[3:]).T + pose[:3]
                d = distance_to_triangles(pts, tris)
                assert d < 0.002, (vessel, finger, k, d)


def in_frame(pose, p):
    """A Y-up world point in a body's (Y-up) frame: a vessel's axis is then +y."""
    return rot(pose[3:]).T @ (p - pose[:3])


def test_jet_runs_from_the_beaker_brim_into_the_tube(demo):
    """While it flows, the jet leaves the beaker at its brim (within the bore) and, after jet_t, crosses the tube's
    mouth plane (perpendicular to the tube's axis, at its top) inside the bore: the end point is exactly at the
    mouth's height along the axis, and the drawn jet (its radius included) is inside the 25 mm bore there (the
    end point is at most 10.2 mm from the axis in this episode)."""
    B, P = demo["bodies"], demo["P"]
    beaker, tube = (next(v for v in demo["vessels"] if v["body"] == k) for k in ("beaker", "tube"))
    for k in np.flatnonzero(demo["jet_t"] > 0):
        t, p0 = demo["jet_t"][k], demo["jet_p0"][k]
        end = p0 + demo["jet_v0"][k] * t - 0.5 * demo["g"] * t * t * np.array([0, 1, 0])
        start = in_frame(P[k, B.index("beaker")], p0)
        assert abs(start[1] - beaker["z1"]) < 0.0015 and np.hypot(start[0], start[2]) < beaker["r"], (k, start)
        local = in_frame(P[k, B.index("tube")], end)
        assert abs(local[1] - tube["z1"]) < 1e-4, (k, local)
        assert np.hypot(local[0], local[2]) + demo["jet_r"][k] < tube["r"], (k, local)


def test_water_fills_the_bore_below_the_surface(demo):
    """pour.js's recipe holds the logged volume: on every frame a vessel shows water (>= 0.05 mL), the world-horizontal
    plane `level` above the vessel's origin cuts its bore cylinder (it lies within the cylinder's height range),
    and the part of the cylinder below it is the logged volume within 0.25 mL (a midpoint grid over the bore)."""
    for k, v in enumerate(demo["vessels"]):
        r, z0, z1 = v["r"], v["z0"], v["z1"]
        g = (np.arange(60) + 0.5) / 60 * 2 * r - r
        x, z = np.meshgrid(g, g)
        disc = np.stack([x.ravel(), z.ravel()], 1)[np.hypot(x, z).ravel() < r]
        ys = z0 + (np.arange(120) + 0.5) / 120 * (z1 - z0)
        pts = np.concatenate([np.insert(disc, 1, y, axis=1) for y in ys])  # bore points, vessel frame, axis +y
        rim = np.array([[r * np.cos(a), y, r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 72) for y in (z0, z1)])
        full = np.pi * r * r * (z1 - z0) * 1e6
        pose = demo["P"][:, demo["bodies"].index(v["body"])]
        shown = np.flatnonzero(demo["water_ml"][:, k] >= 0.05)
        assert len(shown) > 50
        for f in shown:
            up = rot(pose[f, 3:])[1]  # world height of a vessel-frame point = up . p + origin y
            surface = pose[f, 1] + demo["level"][f, k]
            height = rim @ up + pose[f, 1]
            assert height.min() < surface < height.max(), (v["body"], f)
            volume = np.mean(pts @ up + pose[f, 1] <= surface) * full
            assert abs(volume - demo["water_ml"][f, k]) < 0.25, (v["body"], f, volume, demo["water_ml"][f, k])


def test_stand_reaches_the_floor(glb, raw):
    """The stand the sim leaves out: a pedestal under each arm base whose top is at the base's height, table legs
    from the table's underside to the floor, and a floor mat under all of it; the floor is at -BENCH_HEIGHT
    (scene_robot.py), the height main.js raises the cell by, as for the robot cell."""
    bench = float(re.search(r"BENCH_HEIGHT = ([0-9.]+)", (ROOT / "blender" / "scene_robot.py").read_text()).group(1))
    pedestals, table, frame, mat = (to_zup(glb_mesh(glb, n)[0]) for n in ("Pedestals", "static", "TableFrame", "FloorMat"))
    for link in (0, 12):  # fr3_link0, panda_link0
        base = raw["poses"][0, link, :3]
        assert np.abs(raw["poses"][:, link, :3] - base).max() < 1e-6  # the bases never move
        mine = pedestals[np.abs(pedestals[:, :2] - base[:2]).max(1) < 0.25]  # this base's pedestal (0.42 m foot)
        plate = mine[mine[:, 2] > mine[:, 2].max() - 0.021]  # its 20 mm top plate
        assert abs(plate[:, 2].max() - base[2]) < 1e-4
        assert np.abs((plate[:, :2].min(0) + plate[:, :2].max(0)) / 2 - base[:2]).max() < 1e-3  # centred under the base
        assert abs(mine[:, 2].min() + bench) < 1e-4
    assert abs(frame[:, 2].min() + bench) < 1e-4 and abs(frame[:, 2].max() - table[:, 2].min()) < 1e-4
    assert (frame[:, :2] >= table[:, :2].min(0)).all() and (frame[:, :2] <= table[:, :2].max(0)).all()
    assert abs(mat[:, 2].min() + bench) < 1e-4
    everything = np.concatenate([pedestals, table, frame])
    assert (mat[:, :2].min(0) < everything[:, :2].min(0)).all() and (mat[:, :2].max(0) > everything[:, :2].max(0)).all()
