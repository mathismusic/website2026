"""The humanoid treadmill cell: the replay (tools/export_humanoid.py), the model (blender/scene_humanoid.py) and the
constants main.js shares with them."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import load, nodes_by_name

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import export_humanoid  # noqa: E402

MJCF = ROOT / "robot_source" / "humanoid" / "nv_humanoid.xml"


def constant(path, name):
    return float(re.search(rf"^{name}\s*=\s*(-?[0-9.]+)", (ROOT / path).read_text(), re.M).group(1))


def rotate(q, v):
    """Rotate v by xyzw quaternion(s) q."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2 * w * np.cross(u, v) + 2 * np.cross(u, np.cross(u, v))


def conj(q):
    return q * np.array([-1, -1, -1, 1])


@pytest.fixture(scope="module")
def raw():
    """The logged episode, in the sim's Z-up world."""
    return export_humanoid.episode(np.load(export_humanoid.SRC))


@pytest.fixture(scope="module")
def run():
    """The exported replay, turned back to Z-up: (x, y, z) Y-up -> (x, -z, y)."""
    d = json.loads((ROOT / "web" / "assets" / "humanoid_run.json").read_text())
    p = np.array(d["poses"]).reshape(d["frames"], len(d["bodies"]), 7)
    d["zup"] = np.stack([p[..., 0], -p[..., 2], p[..., 1], p[..., 3], -p[..., 5], p[..., 4], p[..., 6]], axis=-1)
    return d


def test_episode_is_one_whole_episode(raw):
    """The env applies a reset the step after `done`: the slice must start at the respawn (torso back at the
    spawn height near the origin) and end on the timeout frame, 999 control steps later."""
    d = np.load(export_humanoid.SRC)
    first = np.flatnonzero(d["done"])[0]
    assert len(raw) == 999
    assert abs(raw[0, 0, 2] - 1.336) < 0.01 and np.linalg.norm(raw[0, 0, :2]) < 0.05
    assert np.linalg.norm(d["body_q"][first + 1, 0, :2]) > 100  # the step after done still continues the old run


def test_bodies_are_the_mjcf_bodies(run):
    assert run["bodies"] == [b.get("name") for b in ET.parse(MJCF).getroot().iter("body")]
    assert run["frames"] == 999 and run["fps"] == pytest.approx(1 / 0.0166)


def test_treadmill_is_a_rigid_turn_about_vertical(raw, run):
    """Each frame is moved by one yaw + horizontal shift for every body: q_out . q_raw^-1 is the same pure
    rotation about z for all 16 bodies, and heights are unchanged."""
    turn = export_humanoid.quat_mul(run["zup"][..., 3:7], conj(raw[..., 3:7]))
    turn *= np.sign(turn[..., 3:4])
    assert np.abs(turn[..., :2]).max() < 1e-4
    assert np.abs(turn - turn[:, :1]).max() < 1e-4
    assert np.abs(run["zup"][..., 2] - raw[..., 2]).max() < 1e-4


def test_belt_moves_with_the_ground(raw, run):
    """The belt's travel must equal how far the ground moves under the runner in the treadmill frame; that is
    what keeps planted feet (as far as they stay planted in the sim) moving with the belt. Recover each frame's
    transform from the torso, map the frame-k origin's world point into frame k+1: it must sit belt-travel
    behind (-x), with no sideways drift. Sideways creep stays under 2 mm per frame (0.12 m/s, far below the sim's
    own foot slip of ~0.5-1 m/s); its largest values (~1 mm) are the first frames, where the heading is held
    while the runner barely moves and its first steps are not exactly along it."""
    q = export_humanoid.quat_mul(run["zup"][:, 0, 3:7], conj(raw[:, 0, 3:7]))
    shift = run["zup"][:, 0, :3] - rotate(q, raw[:, 0, :3])
    ground = rotate(conj(q[:-1]), -shift[:-1])  # world point at each frame's treadmill origin
    moved = rotate(q[1:], ground) + shift[1:]
    travel = np.diff(run["belt"])
    assert np.abs(moved[:, 0] + travel).max() < 1e-3
    assert np.abs(moved[:, 1]).max() < 2e-3
    assert run["belt"][-1] == pytest.approx(143.1, abs=0.1)


def test_feet_stay_on_the_belt(run):
    """Heel and toe (the MJCF foot capsules' ends) stay over the belt and never sink into it."""
    length, width, x = (constant("blender/scene_humanoid.py", n) for n in ("BELT_LENGTH", "BELT_WIDTH", "BELT_X"))
    for foot in ("right_foot", "left_foot"):
        b = run["zup"][:, run["bodies"].index(foot)]
        for end in ((-0.07, 0, 0), (0.14, 0, 0)):
            p = b[:, :3] + rotate(b[:, 3:7], np.array(end))
            assert (x - length / 2 < p[:, 0]).all() and (p[:, 0] < x + length / 2).all()
            assert (np.abs(p[:, 1]) < width / 2).all()
        assert b[:, 2].min() > 0.02  # foot capsule radius 0.027, the sim's contacts let it in ~1 mm


@pytest.fixture(scope="module")
def glb():
    return load("humanoid")


def test_bodies_are_nodes_at_the_origin_shaped_like_the_mjcf(glb):
    """Every body is a node at the origin whose mesh spans its MJCF geoms (capsules: segment +- radius), turned
    Y-up; within the 24-segment spheres' facets (r (1 - cos 7.5 deg) < 1 mm)."""
    idx = nodes_by_name(glb)
    for body in ET.parse(MJCF).getroot().iter("body"):
        node = glb.nodes[idx[body.get("name")]]
        assert node.translation in (None, [0, 0, 0]) and node.rotation in (None, [0, 0, 0, 1])
        pts, r = [], []
        for g in body.findall("geom"):
            ends = g.get("fromto") or g.get("pos", "0 0 0")
            pts += list(np.array(ends.split(), dtype=float).reshape(-1, 3))
            r += [float(g.get("size").split()[0])] * (len(ends.split()) // 3)
        pts, r = np.array(pts), np.array(r)[:, None]
        lo, hi = (pts - r).min(0), (pts + r).max(0)
        lo, hi = np.array([lo[0], lo[2], -hi[1]]), np.array([hi[0], hi[2], -lo[1]])
        acc = glb.accessors[glb.meshes[node.mesh].primitives[0].attributes.POSITION]
        assert np.abs(np.array(acc.min) - lo).max() < 1e-3 and np.abs(np.array(acc.max) - hi).max() < 1e-3


def test_belt_uv_runs_in_tiles_along_the_belt(glb):
    """main.js scrolls the belt by belt-travel / BELT_TILE, which needs u = metres along the belt / TILE."""
    prim = glb.meshes[glb.nodes[nodes_by_name(glb)["Belt"]].mesh].primitives[0]

    def floats(i, width):
        a = glb.accessors[i]
        v = glb.bufferViews[a.bufferView]
        return np.frombuffer(glb.binary_blob()[v.byteOffset + (a.byteOffset or 0):][:a.count * width * 4], np.float32).reshape(-1, width)

    pos, uv = floats(prim.attributes.POSITION, 3), floats(prim.attributes.TEXCOORD_0, 2)
    top = pos[:, 1] > -1e-4
    x0 = constant("blender/scene_humanoid.py", "BELT_X") - constant("blender/scene_humanoid.py", "BELT_LENGTH") / 2
    assert np.abs(uv[top, 0] - (pos[top, 0] - x0) / constant("blender/scene_humanoid.py", "TILE")).max() < 1e-5
    assert glb.materials[prim.material].pbrMetallicRoughness.baseColorTexture is not None


def test_page_constants_match_the_model():
    page = (ROOT / "web" / "main.js").read_text()
    entry = re.search(r"\{ file: 'humanoid\.glb'.*?position: \[([^\]]+)\]", page).group(1)
    assert float(entry.split(",")[1]) == constant("blender/scene_humanoid.py", "BELT_TOP")
    assert float(re.search(r"BELT_TILE = ([0-9.]+)", page).group(1)) == constant("blender/scene_humanoid.py", "TILE")
