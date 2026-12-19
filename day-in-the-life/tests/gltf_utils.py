"""Small readers for the exported GLBs, including forward kinematics over a clip."""
from pathlib import Path

import numpy as np
from pygltflib import GLTF2

ASSETS = Path(__file__).resolve().parent.parent / "web" / "assets"
VRM_REQUIRED = [
    "hips", "spine", "head",
    "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot",
]


def load(name):
    return GLTF2().load(str(ASSETS / f"{name}.glb"))


def nodes_by_name(g):
    return {n.name: i for i, n in enumerate(g.nodes)}


def read(g, accessor_idx):
    acc = g.accessors[accessor_idx]
    view = g.bufferViews[acc.bufferView]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc.type]
    data = g.binary_blob()[view.byteOffset + (acc.byteOffset or 0):][: acc.count * width * 4]
    return np.frombuffer(data, dtype=np.float32).reshape(acc.count, width)


def clip(g, name):
    return next(a for a in g.animations if a.name == name)


def duration(g, name):
    return max(read(g, s.input).max() for s in clip(g, name).samplers)


def channel_keys(g, clip_name, bone, path="rotation"):
    anim, idx = clip(g, clip_name), nodes_by_name(g)[bone]
    ch = next(c for c in anim.channels if c.target.node == idx and c.target.path == path)
    return read(g, anim.samplers[ch.sampler].output)


def loop_closed(q):
    """First and last keys are the same rotation (q and -q are the same rotation)."""
    return min(np.abs(q[0] - q[-1]).max(), np.abs(q[0] + q[-1]).max()) < 1e-6


def _rotation_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def joint_positions(g, clip_name, key):
    """World position (glTF Y-up) of every node at keyframe index `key` of a clip."""
    trs = {i: [np.array(n.translation or [0, 0, 0]), np.array(n.rotation or [0, 0, 0, 1]),
               np.array(n.scale or [1, 1, 1])] for i, n in enumerate(g.nodes)}
    anim = clip(g, clip_name)
    for c in anim.channels:
        values = read(g, anim.samplers[c.sampler].output)
        trs[c.target.node][{"translation": 0, "rotation": 1, "scale": 2}[c.target.path]] = values[min(key, len(values) - 1)]
    parent = {c: i for i, n in enumerate(g.nodes) for c in (n.children or [])}

    def world(i):
        t, r, s = trs[i]
        m = np.eye(4)
        m[:3, :3] = _rotation_matrix(r) * s
        m[:3, 3] = t
        return world(parent[i]) @ m if i in parent else m

    return {n.name: world(i)[:3, 3] for i, n in enumerate(g.nodes)}
