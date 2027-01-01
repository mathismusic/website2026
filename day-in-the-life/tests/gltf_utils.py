"""Small readers for the exported GLBs, including forward kinematics over a clip."""
from pathlib import Path

import numpy as np
from pygltflib import GLTF2

ASSETS = Path(__file__).resolve().parent.parent / "web" / "assets"
MODELS = Path(__file__).resolve().parent.parent / "models"  # as Blender exports them; tools/pack_assets.mjs packs them into ASSETS
VRM_REQUIRED = [
    "hips", "spine", "head",
    "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot",
]


def load(name):
    return GLTF2().load(str(MODELS / f"{name}.glb"))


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


# ---- the avatar's own constants, and its skinned meshes ----
import ast  # noqa: E402

BLENDER = Path(__file__).resolve().parent.parent / "blender"


def source_constants(script):
    """Top-level numeric assignments of a blender/ script (tuples unpacked), e.g. avatar.py's bone lengths, so the
    checks follow the skeleton instead of copying its numbers."""
    out = {}
    for node in ast.parse((BLENDER / script).read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue
        for t in node.targets:
            if isinstance(t, ast.Tuple):
                out.update(zip([e.id for e in t.elts], value))
            elif isinstance(t, ast.Name):
                out[t.id] = value
    return out


AVATAR = source_constants("avatar.py")
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_any(g, accessor_idx):
    """Any accessor (any component type, interleaved or not) as an (count, width) array."""
    acc = g.accessors[accessor_idx]
    view = g.bufferViews[acc.bufferView]
    dtype, width = np.dtype(COMPONENT[acc.componentType]), WIDTH[acc.type]
    stride = view.byteStride or dtype.itemsize * width
    start = view.byteOffset + (acc.byteOffset or 0)
    raw = np.frombuffer(g.binary_blob(), dtype=np.uint8, count=stride * (acc.count - 1) + dtype.itemsize * width,
                        offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (acc.count, dtype.itemsize * width), (stride, 1))
    return rows.copy().view(dtype).reshape(acc.count, width)


def world_matrices(g, clip_name=None, key=0):
    """World 4x4 (glTF Y-up) of every node, by name, at keyframe `key` of a clip (or in the rest pose)."""
    trs = {i: [np.array(n.translation or [0, 0, 0]), np.array(n.rotation or [0, 0, 0, 1]),
               np.array(n.scale or [1, 1, 1])] for i, n in enumerate(g.nodes)}
    if clip_name:
        anim = clip(g, clip_name)
        for c in anim.channels:
            values = read(g, anim.samplers[c.sampler].output)
            trs[c.target.node][{"translation": 0, "rotation": 1, "scale": 2}[c.target.path]] = values[min(key, len(values) - 1)]
    parent = {c: i for i, n in enumerate(g.nodes) for c in (n.children or [])}

    def world(i):
        t, r, s = trs[i]
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = _rotation_matrix(r) * s, t
        return world(parent[i]) @ m if i in parent else m

    return {n.name: world(i) for i, n in enumerate(g.nodes)}


def skinned_meshes(g):
    """{node name: (positions, joints, weights, skin index)} of every skinned primitive (one entry per node; the
    avatar's parts each have one material)."""
    out = {}
    for n in g.nodes:
        if n.mesh is None or n.skin is None:
            continue
        for prim in g.meshes[n.mesh].primitives:
            a = prim.attributes
            out[n.name] = (read_any(g, a.POSITION), read_any(g, a.JOINTS_0), read_any(g, a.WEIGHTS_0), n.skin)
    return out


def skin_vertices(g, name, clip_name=None, key=0, mats=None):
    """Linear-blend-skinned vertex positions (glTF Y-up) of a skinned mesh node, at a clip key or in the rest pose."""
    pos, joints, weights, skin_idx = skinned_meshes(g)[name]
    skin = g.skins[skin_idx]
    mats = mats or world_matrices(g, clip_name, key)
    inv = read_any(g, skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)  # column-major
    joint_m = np.array([mats[g.nodes[j].name] for j in skin.joints]) @ inv
    blend = np.einsum("nk,nkij->nij", weights, joint_m[joints])
    return np.einsum("nij,nj->ni", blend, np.c_[pos, np.ones(len(pos))])[:, :3]


def digit_lengths():
    """{digit: (proximal, intermediate, distal) lengths} from blender/avatar.py's FINGERS and THUMB (the thumb's are
    metacarpal, proximal, distal)."""
    out = {}
    for node in ast.parse((BLENDER / "avatar.py").read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        tuples = [t for t in node.targets if isinstance(t, ast.Tuple)]
        if names == ["FINGERS"]:
            for k, v in zip(node.value.keys, node.value.values):
                out[ast.literal_eval(k)] = ast.literal_eval(v.elts[2])
        elif tuples and "THUMB" in [e.id for e in tuples[0].elts]:
            i = [e.id for e in tuples[0].elts].index("THUMB")
            out["Thumb"] = ast.literal_eval(node.value.elts[i])
    return out


DIGIT_SEGMENTS = {"Thumb": ("Metacarpal", "Proximal", "Distal")}


def fingertips(mats, side):
    """World fingertips (glTF) of one hand: the end of each digit's distal bone (bone nodes have local Y along the
    bone)."""
    return {d: (mats[side + d + "Distal"] @ [0, lengths[2], 0, 1])[:3] for d, lengths in digit_lengths().items()}


def clip_matrices(g, clip_name, keys=None):
    """World 4x4 (glTF Y-up) of every node, by name, at each listed keyframe of a clip (all of them by default):
    world_matrices for many keys, reading the clip once."""
    anim = clip(g, clip_name)
    channels = [(c.target.node, {"translation": 0, "rotation": 1, "scale": 2}[c.target.path], read(g, anim.samplers[c.sampler].output))
                for c in anim.channels]
    n = max(len(v) for _, _, v in channels)
    parent = {c: i for i, nd in enumerate(g.nodes) for c in (nd.children or [])}
    order = []  # parents before children

    def visit(i):
        if i not in order:
            if i in parent:
                visit(parent[i])
            order.append(i)
    for i in range(len(g.nodes)):
        visit(i)
    out = []
    for k in (range(n) if keys is None else keys):
        trs = {i: [np.array(nd.translation or [0, 0, 0]), np.array(nd.rotation or [0, 0, 0, 1]),
                   np.array(nd.scale or [1, 1, 1])] for i, nd in enumerate(g.nodes)}
        for node, slot, values in channels:
            trs[node][slot] = values[min(k, len(values) - 1)]
        world = {}
        for i in order:
            t, r, s = trs[i]
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = _rotation_matrix(r) * s, t
            world[i] = world[parent[i]] @ m if i in parent else m
        out.append({g.nodes[i].name: world[i] for i in world})
    return out
