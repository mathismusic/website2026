"""The FinrayCubeStack robot cell: meshes, the replayed demo, and the calibrated camera.
Build first:  ./build.sh   and   python tools/export_robot_demo.py  (the B=16 press policy by default)
"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import load, nodes_by_name

ROOT = Path(__file__).resolve().parent.parent
CUBE_HALF = 0.02


def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@pytest.fixture(scope="module")
def robot():
    return load("robot")


@pytest.fixture(scope="module")
def demo():
    d = json.loads((ROOT / "web" / "assets" / "robot_demo.json").read_text())
    d["P"] = np.array(d["poses"]).reshape(d["frames"], len(d["bodies"]), 7)
    return d


def vertices(g, name):
    node = g.nodes[nodes_by_name(g)[name]]
    blob, out = g.binary_blob(), []
    for p in g.meshes[node.mesh].primitives:
        a = g.accessors[p.attributes.POSITION]
        v = g.bufferViews[a.bufferView]
        out.append(np.frombuffer(blob[v.byteOffset + (a.byteOffset or 0):][: a.count * 12], np.float32).reshape(-1, 3))
    return np.concatenate(out)


def test_every_replayed_body_is_a_node_at_the_origin(robot, demo):
    """The page sets each body's world pose directly, so its node must carry no transform of its own."""
    names = nodes_by_name(robot)
    for b in demo["bodies"]:
        node = robot.nodes[names[b]]
        assert not node.translation and not node.rotation and not node.scale, b


def test_demo_file(demo):
    assert demo["fps"] == pytest.approx(20.0)  # one pose per policy step: 1200 Hz physics / decimation 60
    assert demo["frames"] == len(demo["poses"])
    q = demo["P"][:, :, 3:]
    assert np.abs(np.linalg.norm(q, axis=2) - 1).max() < 1e-4  # unit quaternions after rounding


def test_fingers_touch_the_held_cube(robot, demo):
    """End-to-end check of mesh axes, the URDF visual rotation, the finger mounts (incl. the exporter's 3.351 mm
    shift for the press policy's sim) and the Z-up -> Y-up pose conversion, applying the replayed poses to the
    exported meshes exactly as the page does. While the red cube is in transit (moved off its start, not yet
    stacked) a pad always touches it and neither pad sinks into it; the press policy first nudges it with one
    finger, so both pads hold it only for part of the transit (at least half a second)."""
    B, P = demo["bodies"], demo["P"]
    red = B.index("cube_red")
    green = B.index("cube_green")
    stacked = lambda k: np.linalg.norm(P[k, red, :3] - (P[k, green, :3] + [0, 2 * CUBE_HALF, 0])) < 0.01
    transit = [k for k in range(demo["frames"]) if np.linalg.norm(P[k, red, :3] - P[0, red, :3]) > 0.03 and not stacked(k)]
    assert len(transit) >= 10

    def gap(k, finger):  # signed distance from the pad to the cube's surface, metres (negative: inside)
        cube, pose = P[k, red], P[k, B.index(finger)]
        world = vertices(robot, finger) @ rot(pose[3:]).T + pose[:3]
        local = (world - cube[:3]) @ rot(cube[3:])
        q = np.abs(local) - CUBE_HALF
        return (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)).min()

    both = 0
    for k in transit:
        g = [gap(k, f) for f in ("panda_leftfinger", "panda_rightfinger")]
        assert min(g) > -0.002 and min(g) < 0.002, (k, g)
        both += max(g) < 0.002
    assert both >= 10, both


def js_constant(text, name):
    return re.search(rf"{name} = (\{{.*?\}});", text).group(1)


def test_replay_ends_stacked(demo):
    """The exported episode is a successful one: red on green within the env's success geometry
    (XY within 10 mm, height difference 4 cm +- 10 mm; Y-up here)."""
    B, P = demo["bodies"], demo["P"]
    red, green = P[-1, B.index("cube_red"), :3], P[-1, B.index("cube_green"), :3]
    assert np.hypot(red[0] - green[0], red[2] - green[2]) <= 0.010
    assert abs((red[1] - green[1]) - 2 * CUBE_HALF) <= 0.010


def test_calibrated_camera_looks_at_the_workspace():
    """REALSENSE in main.js is the camera's pose in the robot base frame (OpenCV axes): its optical axis
    must hit the table near the middle of the target region (where the stacks are built)."""
    text = (ROOT / "web" / "main.js").read_text()
    block = js_constant(text, "REALSENSE")
    p = np.array([float(x) for x in re.search(r"position: \[([^\]]+)\]", block).group(1).split(",")])
    q = np.array([float(x) for x in re.search(r"quaternion: \[([^\]]+)\]", block).group(1).split(",")])
    axis = rot(q / np.linalg.norm(q))[:, 2]
    hit = p + (0.135 - p[2]) / axis[2] * axis  # table surface z = 0.135 in the base frame
    assert abs(hit[0] - 0.585) < 0.10 and abs(hit[1]) < 0.10, hit  # target region centre (0.585, 0)
    assert rot(q / np.linalg.norm(q))[:, 1][2] < 0  # image "down" points down: the camera is upright


def test_bench_height_matches():
    blender = float(re.search(r"BENCH_HEIGHT = ([0-9.]+)", (ROOT / "blender" / "scene_robot.py").read_text()).group(1))
    entry = re.search(r"file: 'robot\.glb'.*?position: \[([^\]]+)\]", (ROOT / "web" / "main.js").read_text()).group(1)
    assert float(entry.split(",")[1]) == blender


def test_painted_orange_with_clearcoat(robot):
    """The Panda's white shells are repainted orange with a clear coat (KHR_materials_clearcoat);
    no near-white material is left on any Panda link."""
    assert "KHR_materials_clearcoat" in (robot.extensionsUsed or [])
    names = nodes_by_name(robot)
    for link in [f"panda_link{i}" for i in range(8)] + ["panda_hand"]:
        for prim in robot.meshes[robot.nodes[names[link]].mesh].primitives:
            mat = robot.materials[prim.material]
            rgb = (mat.pbrMetallicRoughness.baseColorFactor or [1, 1, 1, 1])[:3]
            assert min(rgb) <= 0.8, (link, mat.name, rgb)
    orange = next(m for m in robot.materials if m.name == "panda_orange")
    assert orange.extensions["KHR_materials_clearcoat"]["clearcoatFactor"] == 1


def test_wood_texture_embedded_and_small(robot):
    table = robot.nodes[nodes_by_name(robot)["Table"]]
    mat = robot.materials[robot.meshes[table.mesh].primitives[0].material]
    image = robot.images[robot.textures[mat.pbrMetallicRoughness.baseColorTexture.index].source]
    assert image.mimeType == "image/jpeg"
    assert robot.bufferViews[image.bufferView].byteLength < 1_000_000


def test_wrist_camera_sits_on_the_d405_face():
    """WRIST in main.js is the centre of the D405 box's front face (the +z face, towards the fingertips)."""
    robot_py = (ROOT / "blender" / "scene_robot.py").read_text()
    m = re.search(r"D405_SIZE, D405_CENTER = \(([^)]+)\), \(([^)]+)\)", robot_py)
    size, centre = (np.array([float(x) for x in g.split(",")]) for g in m.groups())
    block = js_constant((ROOT / "web" / "main.js").read_text(), "WRIST")
    p = np.array([float(x) for x in re.search(r"position: \[([^\]]+)\]", block).group(1).split(",")])
    assert np.allclose(p, centre + [0, 0, size[2] / 2])
