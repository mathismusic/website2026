"""One-off: turn MakeHuman's CC0 assets into the avatar's mesh data -> avatar_source/ (build_avatar.py binds it).

Run:  blender -b --factory-startup -P blender/avatar_prep.py -- <mpfb2 data dir> <makehuman system assets dir>
      (mpfb2: github.com/makehumancommunity/mpfb2, src/mpfb/data; system assets: makehuman_system_assets_cc0.zip
       from files.makehumancommunity.org/asset_packs/makehuman_system_assets/; both CC0)

What it does, in MakeHuman's own units (decimetres, Y-up, facing +Z) until the A-pose is posed:
  1. the hm08 base mesh (mpfb2 data/3dobjs/base.obj), shaped by macro targets (young slim man) and a few face and
     arm targets (FACE); the HEAD FIT HOOK in prepare() is where a fitted head's vertex offsets go;
  2. the skeleton joints (centres of the base mesh's joint cubes) and the game_engine rig's skin weights;
  3. proxies fitted to that shape (MakeHuman's mhclo scheme): eyes, brows, lashes, hair, shirt + jeans, trainers;
  4. everything turned into the avatar's frame (metres, Z-up, facing +Y), posed from MakeHuman's A-pose into
     avatar.REST (arms hanging along ARM_HANG, palms in, thumbs forward, legs straight, feet forward) with
     dual-quaternion skinning, and scaled to 1.83 m from the shoe soles to the top of the scalp;
  5. sleeves rolled to the forearm, a short beard shell, a fuller top to the hair, the head cut from the body at a
     ring under the collar (Head: swappable); textures recoloured (medium-brown skin, chambray shirt, mid-blue jeans,
     charcoal trainers, near-black hair) and resized;
  6. the weights mapped onto the avatar's 25 bones (<= 4 per vertex, normalised) and written, with landmarks and the
     joints, to avatar_source/avatar_mesh.npz; it prints the skeleton constants avatar.py must carry.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "avatar_source"
sys.path.insert(0, str(HERE))
import head_apply  # noqa: E402  (the photo-fitted head, assets_src/head/)


# ---------------------------------------------------------------- MakeHuman file readers
def read_obj(path):
    """Wavefront OBJ -> (verts (n,3), uvs (k,2), faces [[(v, vt), ...]], face group names)."""
    verts, uvs, faces, groups, group = [], [], [], [], None
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            verts.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            uvs.append([float(x) for x in w[1:3]])
        elif w[0] == "g":
            group = w[1] if len(w) > 1 else None
        elif w[0] == "f":
            faces.append([(int(c.split("/")[0]) - 1, int(c.split("/")[1]) - 1) for c in w[1:]])
            groups.append(group)
    return np.array(verts), np.array(uvs), faces, groups


def read_target(path):
    """.target(.gz): lines 'vertex dx dy dz' -> (indices, offsets)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    return np.array([int(r[0]) for r in rows], dtype=int), np.array([[float(x) for x in r[1:4]] for r in rows]).reshape(-1, 3)


def read_mhclo(path):
    """Proxy fitting data: per proxy vertex three base-mesh vertices, barycentric weights and an offset (scaled by the
    x/y/z_scale reference distances), plus the base-mesh vertices the proxy hides."""
    refs, weights, offsets, scales, hidden, obj, mode = [], [], [], {}, [], None, None
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if not w or w[0] == "#" or w[0] in ("material", "vertexboneweights_file"):  # these may sit inside the vertex list
            continue
        if mode == "verts" and w[0].isdigit():
            if len(w) == 1:
                refs.append([int(w[0])] * 3), weights.append([1, 0, 0]), offsets.append([0, 0, 0])
            else:
                refs.append([int(x) for x in w[:3]])
                weights.append([float(x) for x in w[3:6]])
                offsets.append([float(x) for x in w[6:9]])
            continue
        if mode == "delete" and (w[0].isdigit() or w[0] == "-"):
            run = False
            for tok in w:
                if tok == "-":
                    run = True
                elif run:
                    hidden.extend(range(hidden[-1] + 1, int(tok) + 1))
                    run = False
                else:
                    hidden.append(int(tok))
            continue
        mode = None
        if w[0] == "obj_file":
            obj = Path(path).parent / w[1]
        elif w[0] in ("x_scale", "y_scale", "z_scale"):
            scales[w[0][0]] = (int(w[1]), int(w[2]), float(w[3]))
        elif w[0] == "verts":
            mode = "verts"
        elif w[0] == "delete_verts":
            mode = "delete"
    return {"refs": np.array(refs), "weights": np.array(weights), "offsets": np.array(offsets),
            "scales": scales, "hidden": np.array(hidden, dtype=int), "obj": obj}


def fit_proxy(clo, base):
    """Proxy vertex positions on the current base-mesh shape (MakeHuman's scheme, base units)."""
    size = [abs(base[a, axis] - base[b, axis]) / d for axis, (a, b, d) in enumerate(clo["scales"][k] for k in "xyz")]
    return np.einsum("nk,nkd->nd", clo["weights"], base[clo["refs"]]) + clo["offsets"] * size


# ---------------------------------------------------------------- shape: macro targets (MakeHuman's interpolation)
MACRO = {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.38, "proportions": 0.5, "height": 0.75,
         "race": {"caucasian": 0.6, "african": 0.2, "asian": 0.2}}
PARTS = {  # macro: [(lowest, highest, low target, high target)], as in mpfb's macro.json
    "gender": [(-0.01, 1.01, "female", "male")],
    "age": [(-0.01, 0.1874998, "baby", "child"), (0.1874999, 0.49998, "child", "young"), (0.49999, 1.01, "young", "old")],
    "muscle": [(-0.01, 0.49998, "minmuscle", "averagemuscle"), (0.49999, 1.01, "averagemuscle", "maxmuscle")],
    "weight": [(-0.01, 0.49998, "minweight", "averageweight"), (0.49999, 1.01, "averageweight", "maxweight")],
    "proportions": [(-0.01, 0.4999, "uncommonproportions", ""), (0.50, 1.01, "", "idealproportions")],
    "height": [(-0.01, 0.49, "minheight", ""), (0.51, 1.01, "", "maxheight")],
}


def components(name, value):
    out = []
    for lo, hi, low, high in PARTS[name]:
        if lo < value < hi:
            p = (value - lo) / (hi - lo)
            out += [(t, w) for t, w in ((low, 1 - p), (high, p)) if t]
    return out


def macro_stack(m, cutoff=0.01):
    """[(target path under targets/macrodetails, weight)] for macro settings m."""
    c = {k: components(k, m[k]) for k in PARTS}
    stack = []
    for race, rw in m["race"].items():
        for g, gw in c["gender"]:
            for a, aw in c["age"]:
                stack.append((f"{race}-{g}-{a}", rw * gw * aw))
    for g, gw in c["gender"]:
        for a, aw in c["age"]:
            for mu, mw in c["muscle"]:
                for we, ww in c["weight"]:
                    stack.append((f"universal-{g}-{a}-{mu}-{we}", gw * aw * mw * ww))
                    for extra, key in (("proportions", "proportions"), ("height", "height")):
                        for e, ew in c[key]:
                            stack.append((f"{extra}/{g}-{a}-{mu}-{we}-{e}", gw * aw * mw * ww * ew))
    return [(t, w) for t, w in stack if w > cutoff]


def shape(base, targets_dir, macro, face):
    """Base vertices with the macro stack and the face targets {path: weight} added."""
    v = base.copy()
    for name, w in macro_stack(macro):
        idx, d = read_target(Path(targets_dir) / "macrodetails" / f"{name}.target.gz")
        v[idx] += w * d
    for name, w in face.items():
        idx, d = read_target(Path(targets_dir) / f"{name}.target.gz")
        v[idx] += w * d
    return v


def joint_positions(verts, faces, groups):
    """{joint name: centre of its cube} from the base mesh's joint-* face groups."""
    members = {}
    for f, g in zip(faces, groups):
        if g and g.startswith("joint-"):
            members.setdefault(g[6:], set()).update(v for v, _ in f)
    return {k: verts[sorted(s)].mean(0) for k, s in members.items()}


# ---------------------------------------------------------------- textures (numpy RGBA in [0,1], rows bottom-up like UV v)
def load_image(path):
    import bpy
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def save_image(arr, path, quality=88):
    """JPEG (no alpha) or PNG by extension."""
    import bpy
    h, w = arr.shape[:2]
    img = bpy.data.images.new(Path(path).stem, w, h, alpha=str(path).endswith(".png"))
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG" if str(path).endswith(".png") else "JPEG"
    img.save(filepath=str(path), quality=quality)
    bpy.data.images.remove(img)


def shrink(arr, factor):
    """Box-filter downscale by an integer factor."""
    h, w, c = arr.shape
    return arr.reshape(h // factor, factor, w // factor, factor, c).mean((1, 3))


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


SKIN_TARGET = np.array([140, 97, 72]) / 255   # medium brown (sRGB): every region of the skin is brought to it
HAIR_COLOUR = np.array([34, 26, 22]) / 255     # near-black dark brown


def box_blur(img, r):
    """Mean over a (2r+1)^2 window (edges clamped), by cumulative sums."""
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        n = out.shape[axis]
        out = (np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, range(n), axis=axis)) / (2 * r + 1)
    return out


def skin_texture(light, dark):
    """The light-skinned texture's detail at one even medium-brown: each texel divided by its neighbourhood mean (so
    face, neck, arms and hands all land on the same tone; a little of the regional variation is kept for the lips,
    palms and soles), with the dark-skinned texture's painted hair (scalp, hairline, sideburns) laid in dark."""
    rgb = light[..., :3]
    local = box_blur(rgb, 24)
    region = local / local[900:1500, 300:900].reshape(-1, 3).mean(0)  # 1 on the torso
    out = np.clip(SKIN_TARGET * (rgb / np.maximum(local, 1e-3)) * region ** 0.35, 0, 1)
    lum = dark[..., :3] @ [0.3, 0.59, 0.11]
    hair = smoothstep(0.17, 0.09, lum)  # painted hair is far darker than the dark skin (~0.27)
    hair[:, :1300] = 0  # only the head island (right of the body islands)
    # a soft hairline: the mask feathered over ~1 cm and broken into short streaks where it fades
    soft = box_blur(hair[..., None], 10)[..., 0]
    streaks = np.random.default_rng(13).random(hair.shape)
    streaks = sum(np.roll(streaks, k, 0) for k in range(4)) / 4
    hair = np.clip(soft * (1.25 + 1.2 * (streaks - 0.5)), 0, 1)
    out = out * (1 - 0.85 * hair[..., None]) + 0.85 * hair[..., None] * HAIR_COLOUR * (0.7 + 0.6 * streaks)[..., None]
    return np.concatenate([out, np.ones_like(out[..., :1])], -1)


def hair_texture(src, alpha_gain=1.0):
    """MakeHuman's light-brown hair card texture, recoloured near-black brown; its alpha kept (times alpha_gain:
    the brows' and lashes' soft alpha would mostly fall under the 0.5 clip)."""
    lum = src[..., :3] @ [0.3, 0.59, 0.11]
    mean = lum[src[..., 3] > 0.5].mean()
    rgb = np.clip(HAIR_COLOUR * (lum / mean)[..., None] ** 1.2, 0, 1)
    return np.concatenate([rgb, np.clip(src[..., 3:] * alpha_gain, 0, 1)], -1)


# ---------------------------------------------------------------- beard: a density over the face, in cm from the mouth joint
# (MakeHuman axes: x to his left, y up, z forward). Measured on the shaped head: eye centres y +3.5, nose tip
# (y -1.5, z 11.9), mouth line y -4.3, chin y -8.5, throat y -11, ear at z -2.7.
def beard_density(p):
    """Short, neat full beard + moustache: in front of the ears, below a clean cheek line running from the sideburn
    (1.5 cm above the mouth line, at the ear) straight down to the mouth corner, above a neckline that follows the
    jaw 1.5 cm under it, the lips bare; the moustache joins it at the mouth corners. Soft 2 mm edges."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    soft = lambda d: smoothstep(-0.1, 0.1, d)  # d > 0 inside
    top = 1.5 - 4.8 * np.clip((z + 0.5) / 9.0, 0, 1)           # cheek line
    bottom = -10.0 + 4.0 * np.clip((2 - z) / 3.5, 0, 1)        # neckline, rising to under the ear
    back = -1.5 + 1.8 * smoothstep(-4.5, -3, y)                 # in front of the ear; behind it only under the lobe
    lips = (x / 2.5) ** 2 + ((y + 4.35) / 1.15) ** 2           # < 1 on the lips
    cheeks = soft(top - y) * soft(z - back) * soft(7.3 - np.abs(x))
    moustache = soft(-2.3 - y) * soft(y + 3.6) * soft(2.9 - np.abs(x)) * soft(z - 8)  # under the nose, over the lip
    return np.maximum(cheeks, moustache) * soft(y - bottom) * soft(np.sqrt(lips) - 1)


# ---------------------------------------------------------------- MakeHuman's game_engine rig and its weights
def read_rig(rig_json, weights_json, n_verts):
    """Bones in parent-first order: [(name, parent, head joint, tail joint)], and the (n_verts, n_bones) weights."""
    rig = json.loads(Path(rig_json).read_text())
    order, todo = [], dict(rig)
    while todo:  # parents before children
        for name, b in list(todo.items()):
            if b["parent"] in (None, "") or b["parent"] not in todo:
                head = b["head"].get("cube_name")
                order.append((name, b["parent"] or None, head, b["tail"].get("cube_name") or head))
                del todo[name]
    index = {name: i for i, (name, *_) in enumerate(order)}
    W = np.zeros((n_verts, len(order)))
    for bone, pairs in json.loads(Path(weights_json).read_text())["weights"].items():
        for v, w in pairs:
            W[v, index[bone]] = w
    return order, W


# MakeHuman bone -> avatar bone ({s} = left/right, {x} = l/r)
BONE_MAP = {"Root": "hips", "pelvis": "hips", "spine_01": "spine", "spine_02": "spine", "spine_03": "chest",
            "clavicle_l": "chest", "clavicle_r": "chest", "neck_01": "neck", "head": "head"}
for s_, x_ in (("left", "l"), ("right", "r")):
    BONE_MAP.update({f"upperarm_{x_}": f"{s_}UpperArm", f"lowerarm_{x_}": f"{s_}LowerArm", f"hand_{x_}": f"{s_}Hand",
                     f"thumb_01_{x_}": f"{s_}ThumbMetacarpal", f"thumb_02_{x_}": f"{s_}ThumbProximal",
                     f"thumb_03_{x_}": f"{s_}ThumbDistal", f"thigh_{x_}": f"{s_}UpperLeg",
                     f"calf_{x_}": f"{s_}LowerLeg", f"foot_{x_}": f"{s_}Foot", f"ball_{x_}": f"{s_}Foot"})
    for finger, vrm in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Little")):
        BONE_MAP.update({f"{finger}_01_{x_}": f"{s_}{vrm}Proximal", f"{finger}_02_{x_}": f"{s_}{vrm}Intermediate",
                         f"{finger}_03_{x_}": f"{s_}{vrm}Distal"})


# ---------------------------------------------------------------- frames and rotations (numpy)
TO_AVATAR = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) * 0.1  # MakeHuman (dm, Y-up, facing +Z) -> metres, Z-up, facing +Y


def unit(v):
    return v / np.linalg.norm(v)


def rotation_between(a, b):
    """Smallest rotation matrix taking direction a to direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), np.dot(a, b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def frame_rotation(a, c, a2, c2):
    """Rotation taking the right-handed frame (a, c', a x c') to (a2, c2', a2 x c2'), c' = c made perpendicular to a."""
    def basis(x, y):
        x = unit(x)
        y = unit(y - np.dot(y, x) * x)
        return np.column_stack([x, y, np.cross(x, y)])
    return basis(a2, c2) @ basis(a, c).T


def quat(m):
    """Rotation matrix -> quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return np.array([w, x, y, z])


def qmul(a, b):
    """Quaternion products, broadcasting over leading axes."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def dq_skin(points, weights, rotations, translations):
    """Dual-quaternion skinning: each bone moves p to R p + t; vertices blend the bones' dual quaternions."""
    qr = np.array([quat(r) for r in rotations])                                  # (B, 4)
    qd = 0.5 * qmul(np.concatenate([np.zeros((len(qr), 1)), translations], 1), qr)
    lead = qr[np.argmax(weights, 1)]                                             # keep every blend in one hemisphere
    sign = np.sign(np.einsum("nd,bd->nb", lead, qr))
    sign[sign == 0] = 1
    w = weights * sign
    br, bd = w @ qr, w @ qd
    norm = np.linalg.norm(br, axis=1, keepdims=True)
    br, bd = br / norm, bd / norm
    conj = br * [1, -1, -1, -1]
    pq = np.concatenate([np.zeros((len(points), 1)), points], 1)
    rotated = qmul(qmul(br, pq), conj)[:, 1:]
    t = 2 * qmul(bd, conj)[:, 1:]
    return rotated + t


# ---------------------------------------------------------------- posing MakeHuman's A-pose into avatar.REST
UP, DOWN, FWD = np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0])
FINGERS = ("index", "middle", "ring", "pinky")


def hang(x):
    """avatar.ARM_HANG for side x ('l'/'r'): the slight A-pose, the left arm toward -X."""
    return unit(np.array([0.17 if x == "r" else -0.17, 0, -1]))


def thumb_dir(x):
    return unit(hang(x) + 0.8 * FWD)


def rest_rotations(order, J):
    """World rotation of every MakeHuman bone that takes its A-pose to avatar.REST's directions (joints J in the
    avatar's axes): arms straight along ARM_HANG, hands with the palm toward the thigh and the index side forward,
    each finger straight (half MakeHuman's spread: a relaxed hand), thumbs along avatar.thumb_dir, legs straight
    down, feet pointing +Y.
    The trunk, neck and head keep MakeHuman's shape."""
    head = {name: J[h[6:]] for name, _, h, _ in order}
    tail = {name: J[t[6:]] for name, _, _, t in order}
    parent = {name: p for name, p, _, _ in order}
    d = lambda b: tail[b] - head[b]
    R = {}
    for name, p, _, _ in order:
        Rp = R.get(p, np.eye(3))
        x = name[-1]
        if name.startswith("upperarm"):
            R[name] = rotation_between(d(name), hang(x))
        elif name.startswith("lowerarm"):
            R[name] = rotation_between(Rp @ d(name), hang(x)) @ Rp
        elif name.startswith("hand"):
            a = np.mean([head[f"{f}_01_{x}"] for f in FINGERS], 0) - head[name]
            c = head[f"index_01_{x}"] - head[f"pinky_01_{x}"]
            R[name] = frame_rotation(a, c, hang(x), FWD)
        elif name.split("_")[0] in FINGERS:  # each finger straight, along its knuckle-to-tip line in the hand's plane
            f, hand = name.split("_")[0], f"hand_{x}"
            a = unit(np.mean([head[f"{g}_01_{x}"] for g in FINGERS], 0) - head[hand])
            c = head[f"index_01_{x}"] - head[f"pinky_01_{x}"]
            c = unit(c - np.dot(c, a) * a)
            whole = tail[f"{f}_03_{x}"] - head[f"{f}_01_{x}"]
            target = np.dot(whole, a) * hang(x) + 0.5 * np.dot(whole, c) * FWD  # no curl, half MakeHuman's spread
            R[name] = rotation_between(Rp @ d(name), target) @ Rp
        elif name.startswith("thumb"):
            R[name] = rotation_between(Rp @ d(name), thumb_dir(x)) @ Rp
        elif name.startswith(("thigh", "calf")):
            R[name] = rotation_between(Rp @ d(name), DOWN) @ Rp
        elif name.startswith("foot"):
            toe = tail[f"ball_{x}"] - head[name]
            R[name] = rotation_between(toe * [1, 1, 0], FWD)  # yaw only: the sole stays flat
        else:
            R[name] = Rp
    return R


def bone_transforms(order, J, R):
    """(rotations, translations) per bone: p -> R p + t, each bone turning about its own head, which follows its
    parent."""
    head = {name: J[h[6:]] for name, _, h, _ in order}
    rot, trans, moved = [], [], {}
    for name, p, _, _ in order:
        new_head = head[name] if p is None else moved[p](head[name])
        t = new_head - R[name] @ head[name]
        moved[name] = lambda q, r=R[name], t=t: r @ q + t
        rot.append(R[name]), trans.append(t)
    return np.array(rot), np.array(trans), moved


# ---------------------------------------------------------------- assembly
FACE = {  # MakeHuman face targets: a slim, longer face with a defined jaw and a straight, prominent nose
    "head/head-rectangular": 0.3, "head/head-oval": 0.3, "head/head-fat-decr": 0.7, "head/head-scale-horiz-decr": 0.25,
    "head/head-scale-vert-incr": 0.25, "head/head-age-incr": 0.3, "chin/chin-height-incr": 0.35,
    "chin/chin-prominent-incr": 0.35, "chin/chin-width-decr": 0.15, "neck/neck-double-decr": 0.8,
    "cheek/l-cheek-volume-decr": 0.5, "cheek/r-cheek-volume-decr": 0.5, "cheek/l-cheek-bones-incr": 0.3,
    "cheek/r-cheek-bones-incr": 0.3, "nose/nose-scale-vert-incr": 0.4, "nose/nose-scale-depth-incr": 0.4,
    "nose/nose-hump-incr": 0.15, "nose/nose-point-width-decr": 0.2, "eyebrows/eyebrows-trans-down": 0.3,
    # body: MakeHuman's arms hang ~5 cm short of the usual fingertip height (0.38 of stature); hands a touch smaller
    "arms/measure-upperarm-length-incr": 0.6, "arms/measure-lowerarm-length-incr": 0.3,
    "hands/l-hand-scale-decr": 0.3, "hands/r-hand-scale-decr": 0.3,
}
MACRO.update({"weight": 0.3, "age": 0.55, "height": 0.57, "race": {"caucasian": 0.8, "african": 0.15, "asian": 0.05}})
PROXIES = {  # part: mhclo under the system assets
    "Eyes": "eyes/high-poly/high-poly.mhclo", "Brows": "eyebrows/eyebrow009/eyebrow009.mhclo",
    "Lashes": "eyelashes/eyelashes01/eyelashes01.mhclo", "Hair": "hair/short01/short01.mhclo",
    "Outfit": "clothes/male_casualsuit01/male_casualsuit01.mhclo", "Shoes": "clothes/shoes06/shoes06.mhclo",
}
HEIGHT = 1.83  # m, top of the scalp above the soles in the rest pose


def triangles(faces):
    """Polygons [[(v, vt), ...]] -> triangle fans (vertex and uv indices)."""
    return [(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)]


def vertex_normals(verts, t):
    """Area-weighted vertex normals of triangles t (m, 3) of vertex indices."""
    n = np.cross(verts[t[:, 1]] - verts[t[:, 0]], verts[t[:, 2]] - verts[t[:, 0]])
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def prepare(data, assets):
    """Every mesh part in the avatar's rest frame: {part: dict(verts, tris (vertex idx), uvs (per corner), W (MH bone
    weights))}, the posed joints, and the MakeHuman rig order."""
    data, assets = Path(data), Path(assets)
    base, base_uv, faces, groups = read_obj(data / "3dobjs/base.obj")
    shaped = shape(base, data / "targets", MACRO, FACE)
    # The photo-fitted head's per-vertex offsets go on before the joints are measured and the proxies (eyes, lashes,
    # clothes) are fitted to the shape, so they follow the new head. Base-mesh indices are those of base.obj.
    shaped = head_apply.apply_offsets(shaped)
    J = joint_positions(shaped, faces, groups)
    order, W = read_rig(data / "rigs/standard/rig.game_engine.json", data / "rigs/standard/weights.game_engine.json",
                        len(base))
    parts, hidden = {}, set()
    body = [f for f, g in zip(faces, groups) if g == "body"]
    for name, rel in PROXIES.items():
        clo = read_mhclo(assets / rel)
        _, uv, pf, _ = read_obj(clo["obj"])
        w = np.einsum("nk,nkb->nb", np.clip(clo["weights"], 0, None), W[clo["refs"]])
        tri = triangles(pf)
        parts[name] = {"verts": fit_proxy(clo, shaped), "tris": np.array([[c[0] for c in t] for t in tri]),
                       "uvs": np.array([[uv[c[1]] for c in t] for t in tri]),
                       "uv_idx": np.array([[c[1] for c in t] for t in tri]), "W": w / w.sum(1, keepdims=True)}
        hidden.update(clo["hidden"].tolist())
    tri = triangles(body)
    parts["Body"] = {"verts": shaped, "base": np.arange(len(shaped)), "tris": np.array([[c[0] for c in t] for t in tri]),
                     "uvs": np.array([[base_uv[c[1]] for c in t] for t in tri]), "W": W,
                     "hidden": np.isin(np.arange(len(shaped)), sorted(hidden)),
                     "beard": beard_density((shaped - J["mouth"]) * 10)}
    # into the avatar's axes, then from the A-pose into the rest pose
    J = {k: TO_AVATAR @ p for k, p in J.items()}
    R = rest_rotations(order, J)
    rot, trans, moved = bone_transforms(order, J, R)
    for p in parts.values():
        p["verts"] = dq_skin(p["verts"] @ TO_AVATAR.T, p["W"], rot, trans)
    owner = {}
    for name, _, h, t in order:
        owner.setdefault(h[6:], name)
        owner.setdefault(t[6:], name)  # tips (finger ends, toes) move with the bone that ends there
    J = {k: moved[owner[k]](p) if k in owner else p for k, p in J.items()}
    # scale to HEIGHT standing on the soles, hips joints centred over the origin
    sole = parts["Shoes"]["verts"][:, 2].min()
    top = parts["Body"]["verts"][:13380, 2].max()
    scale = HEIGHT / (top - sole)
    hips = (J["l-upper-leg"] + J["r-upper-leg"]) / 2
    origin = np.array([hips[0], hips[1], sole])
    for p in parts.values():
        p["verts"] = (p["verts"] - origin) * scale
    J = {k: (p - origin) * scale for k, p in J.items()}
    return parts, J, order, scale


def map_weights(W, order, bones):
    """MakeHuman bone weights -> avatar bones: summed through BONE_MAP, the 4 largest kept, normalised.
    Returns (indices (n,4) into `bones`, weights (n,4))."""
    M = np.zeros((len(order), len(bones)))
    for i, (name, *_) in enumerate(order):
        M[i, bones.index(BONE_MAP[name])] = 1
    A = W @ M
    idx = np.argsort(-A, axis=1)[:, :4]
    w = np.take_along_axis(A, idx, 1)
    w[w < 1e-3] = 0
    return idx, w / w.sum(1, keepdims=True)


TOE_HEIGHT = 0.04  # the scenes plant the toe tip (the Foot bone's tail) this far above the ground


def measure_skeleton(J):
    """avatar.py's skeleton constants from the posed joints (right side; the left mirrors it)."""
    r = lambda k: J["r-" + k]
    hip, knee, ankle = r("upper-leg"), r("knee"), r("ankle")
    z = {k: J[k][2] for k in ("spine-4", "spine-2", "neck", "head")}
    wrist, a = r("hand"), hang("r")
    foot_drop = 0.03 / np.hypot(0.12, 0.03)  # avatar.FOOT_DIR: 0.12 forward, 0.03 down
    return {
        "TRUNK": [("hips", z["spine-4"] - hip[2]), ("spine", z["spine-2"] - z["spine-4"]),
                  ("chest", z["neck"] - z["spine-2"]), ("neck", z["head"] - z["neck"]), ("head", HEIGHT - z["head"])],
        "SHOULDER": r("shoulder") - [0, 0, z["spine-2"]],
        "UPPER_ARM": np.linalg.norm(r("elbow") - r("shoulder")), "LOWER_ARM": np.linalg.norm(wrist - r("elbow")),
        "FINGERS": {name: (r(f"finger-{i}-1") - wrist, unit(r(f"finger-{i}-4") - r(f"finger-{i}-1")),
                           tuple(np.linalg.norm(r(f"finger-{i}-{j + 1}") - r(f"finger-{i}-{j}")) for j in (1, 2, 3)))
                    for name, i in (("Index", 2), ("Middle", 3), ("Ring", 4), ("Little", 5))},
        "THUMB_ROOT": r("finger-1-1") - wrist,
        "THUMB": tuple(np.linalg.norm(r(f"finger-1-{j + 1}") - r(f"finger-1-{j}")) for j in (1, 2, 3)),
        "HIP_JOINT": hip - [0, 0, hip[2]], "UPPER_LEG": hip[2] - knee[2], "LOWER_LEG": knee[2] - ankle[2],
        "ANKLE": ankle[2], "FOOT": (ankle[2] - TOE_HEIGHT) / foot_drop,
    }


# ---------------------------------------------------------------- geometry edits after posing (avatar frame, metres)
SLEEVE_CUT = 0.35  # the rolled sleeve ends this fraction of the way from elbow to wrist
CUFF = [(0.000, "skin", 0.002), (0.002, "sleeve", 0.002), (-0.010, "sleeve", 0.010), (-0.035, "sleeve", 0.011),
        (-0.050, "sleeve", 0.007), (-0.056, "sleeve", -0.002)]  # rings: (axial offset from the cut, radius base, extra)
SECTORS = 24
CUFF_PATCH = (0.03, 0.16)  # the cuff's fabric in the outfit's texture (along the arm, round it), at the sleeves' scale


def forearm_coords(p, J, x):
    """(distance along the forearm from the elbow, distance from its axis) of points p, side x."""
    e, a = J[f"{x}-elbow"], hang(x)
    s = (p - e) @ a
    return s, np.linalg.norm(p - e - s[:, None] * a, axis=1)


def drop_faces(part, bad_face):
    part["tris"], part["uvs"] = part["tris"][~bad_face], part["uvs"][~bad_face]
    if "uv_idx" in part:
        part["uv_idx"] = part["uv_idx"][~bad_face]


def roll_sleeves(body, outfit, J, cuff_uv):
    """Cut the shirt sleeves at SLEEVE_CUT down the forearm, uncover the skin below, and wrap a rolled cuff (a thick
    tube from the cut up toward the elbow) round each sleeve end. The cuff takes its weights from the nearest sleeve
    vertex and a patch of shirt fabric (cuff_uv: its corner, CUFF_PATCH its size) for its texture."""
    new_v, new_t, new_uv, new_w = [], [], [], []
    for x in ("l", "r"):
        L = np.linalg.norm(J[f"{x}-hand"] - J[f"{x}-elbow"])
        cut = SLEEVE_CUT * L
        s_o, r_o = forearm_coords(outfit["verts"], J, x)
        s_b, r_b = forearm_coords(body["verts"], J, x)
        arm_o, arm_b = r_o < 0.09, r_b < 0.07
        drop_faces(outfit, ((s_o > cut) & arm_o)[outfit["tris"]].all(1))
        body["hidden"] &= ~((s_b > cut - 0.03) & arm_b)  # skin from just under the cuff down is shown
        a = hang(x)
        u = unit(FWD - (FWD @ a) * a)
        w = np.cross(a, u)
        theta = lambda p: np.arctan2((p - J[f"{x}-elbow"]) @ w, (p - J[f"{x}-elbow"]) @ u)
        sector = lambda p: ((theta(p) + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
        near_o = arm_o & (np.abs(s_o - cut) < 0.025)
        near_b = arm_b & (np.abs(s_b - cut) < 0.02)
        radius = {}
        for key, near, r, pts in (("sleeve", near_o, r_o, outfit["verts"]), ("skin", near_b, r_b, body["verts"])):
            sec = sector(pts[near])
            radius[key] = np.array([r[near][sec == k].max() if np.any(sec == k) else r[near].mean()
                                    for k in range(SECTORS)])
        base = len(outfit["verts"]) + sum(len(v) for v in new_v)
        cols = SECTORS + 1  # the last column repeats the first, so the texture patch doesn't wrap
        ring_pts = []
        for offset, key, extra in CUFF:
            for k in range(cols):
                th = -np.pi + (k + 0.5) * 2 * np.pi / SECTORS
                r = radius[key][k % SECTORS] + extra
                ring_pts.append(J[f"{x}-elbow"] + (cut + offset) * a + r * (np.cos(th) * u + np.sin(th) * w))
        ring_pts = np.array(ring_pts)
        sleeve_idx = np.flatnonzero(arm_o & (s_o < cut + 0.01) & (s_o > cut - 0.08))
        nearest = sleeve_idx[np.argmin(np.linalg.norm(outfit["verts"][sleeve_idx][None] - ring_pts[:, None], axis=2), 1)]
        uv = np.array([[cuff_uv[0] + CUFF_PATCH[0] * i / (len(CUFF) - 1), cuff_uv[1] + CUFF_PATCH[1] * k / SECTORS]
                       for i in range(len(CUFF)) for k in range(cols)])
        tris = []
        for i in range(len(CUFF) - 1):
            for k in range(SECTORS):
                q = [i * cols + k, (i + 1) * cols + k, (i + 1) * cols + k + 1, i * cols + k + 1]
                tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        tris = np.array(tris)
        new_t += (tris + base).tolist()
        new_uv += uv[tris].tolist()
        new_v.append(ring_pts), new_w.append(outfit["W"][nearest])
    outfit["verts"] = np.concatenate([outfit["verts"], *new_v])
    outfit["W"] = np.concatenate([outfit["W"], *new_w])
    outfit["tris"] = np.concatenate([outfit["tris"], np.array(new_t)])
    outfit["uvs"] = np.concatenate([outfit["uvs"], np.array(new_uv)])
    outfit["uv_idx"] = np.concatenate([outfit["uv_idx"], -np.ones((len(new_t), 3), dtype=int)])


def plainest_patch(texture, mask, size):
    """The (u, v) corner of the size = (du, dv) patch wholly inside mask where the texture's brightness varies least."""
    n = len(mask)
    w, h = (round(d * n) for d in size)
    def window_sum(a):
        c = np.pad(a.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
    lum = texture[..., :3].mean(-1)
    variance = window_sum(lum ** 2) / (w * h) - (window_sum(lum) / (w * h)) ** 2
    variance[window_sum(~mask) > 0.5] = np.inf
    y, x = np.unravel_index(variance.argmin(), variance.shape)
    return x / n, y / n


def beard_shell(body, thickness=0.0035):
    """The bearded skin faces again, pushed out along the normals by up to `thickness` (more at the chin, none at
    the soft edges), sharing the body's UVs and weights. Faces whose corners are all bare are left out."""
    d = body["beard"]
    faces = np.flatnonzero((d[body["tris"]] > 0.02).any(1))
    used = np.unique(body["tris"][faces])
    remap = -np.ones(len(body["verts"]), dtype=int)
    remap[used] = np.arange(len(used))
    n = vertex_normals(body["verts"], body["tris"])
    lift = thickness * d[used] ** 0.5
    return {"verts": body["verts"][used] + n[used] * lift[:, None], "tris": remap[body["tris"][faces]],
            "uvs": body["uvs"][faces], "W": body["W"][used], "beard": d[used]}


def split_head(body, seam):
    """Move the faces above height `seam` (the neck, inside the collar) out of `body` into a new head part. The seam
    vertices are in both, with the same positions and weights, so the two skin together without a crack."""
    head_face = body["verts"][body["tris"]][..., 2].mean(1) > seam
    head = {k: body[k] for k in ("verts", "tris", "uvs", "W", "beard", "base")}
    compact(head, head_face)
    compact(body, ~head_face)
    return head


def landmarks(body, hair, J):
    """Points the glasses and headset are built around (avatar rest frame)."""
    v = body["verts"]
    eye_l, eye_r = J["l-eye"], J["r-eye"]
    band = v[np.abs(v[:, 2] - eye_l[2]) < 0.015]
    front = v[(np.abs(v[:, 0]) < 0.004) & (np.abs(v[:, 2] - (eye_l[2] + 0.002)) < 0.01)]
    hv = hair["verts"]
    hband = hv[np.abs(hv[:, 2] - eye_l[2]) < 0.03]
    return {
        "eye_l": eye_l, "eye_r": eye_r,
        "bridge": front[np.argmax(front[:, 1])],            # skin over the nose bridge, at the eyes' height
        "ear_l": band[np.argmin(band[:, 0])], "ear_r": band[np.argmax(band[:, 0])],  # widest point = the ears
        "head_top": v[np.argmax(v[:, 2])],
        "hair_half_width": np.abs(hband[:, 0]).max() if len(hband) else np.abs(band[:, 0]).max(),
        "hair_back": min(hband[:, 1].min() if len(hband) else 0, band[:, 1].min()),
    }


# ---------------------------------------------------------------- UV-space painting
def rasterize(uv_tris, values, size):
    """Interpolate per-corner values (m, 3, c) over UV triangles (m, 3, 2) into a (size, size, c) image (rows from
    v = 0 up, like Blender's pixels); returns the image and its coverage mask."""
    img, mask = np.zeros((size, size, values.shape[-1])), np.zeros((size, size), bool)
    for t, val in zip(uv_tris * size - 0.5, values):
        lo, hi = np.floor(t.min(0)).astype(int), np.ceil(t.max(0)).astype(int)
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], size - 1), min(hi[1], size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        (ax, ay), (bx, by), (cx, cy) = t
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / det
        l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / det
        l3 = 1 - l1 - l2
        inside = (l1 > -0.05) & (l2 > -0.05) & (l3 > -0.05)  # a little past the edges, so islands don't seam
        img[ys[inside], xs[inside]] = (l1[..., None] * val[0] + l2[..., None] * val[1] + l3[..., None] * val[2])[inside]
        mask[ys[inside], xs[inside]] = True
    return img, mask


def dilate(img, mask, steps):
    """Grow covered pixels into uncovered neighbours, `steps` times (keeps texture filtering off island borders)."""
    img, mask = img.copy(), mask.copy()
    for _ in range(steps):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            src = np.roll(np.roll(mask, dy, 0), dx, 1) & ~mask
            img[src] = np.roll(np.roll(img, dy, 0), dx, 1)[src]
            mask = mask | src
    return img, mask


def uv_islands(uv_idx):
    """Island label per triangle: triangles sharing a UV vertex are joined (union-find)."""
    parent = np.arange(uv_idx.max() + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in uv_idx:
        for p, q in ((a, b), (b, c)):
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rp] = rq
    return np.array([find(t[0]) for t in uv_idx])


SHIRT = np.array([148, 172, 199]) / 255   # chambray light blue (sRGB)
JEANS = np.array([62, 88, 130]) / 255     # mid-blue denim
BEARD = np.array([38, 28, 22]) / 255


def outfit_texture(diffuse, ao, shirt_mask):
    """MakeHuman's navy shirt + grey-blue jeans recoloured: the shirt to chambray (light blue with a fine heathered
    weave), the jeans to mid-blue, both keeping the original folds and seams (luminance) and the baked AO.
    (Pixels of 8-bit images come back sRGB-encoded, so all the colour arithmetic here is in sRGB.)"""
    rgb, occ = diffuse[..., :3], ao[..., :1]
    lum = rgb @ [0.2126, 0.7152, 0.0722]
    out = np.empty_like(rgb)
    for target, sel in ((SHIRT, shirt_mask), (JEANS, ~shirt_mask)):
        m = lum[sel].mean()
        out[sel] = target * np.clip(lum[sel] / m, 0, 2.5)[:, None] ** 0.8
    rng = np.random.default_rng(7)
    weave = 1 + 0.06 * rng.standard_normal(lum.shape)  # per-texel heathering, shirt only
    out[shirt_mask] *= weave[shirt_mask][:, None]
    out *= 0.35 + 0.65 * occ
    return np.concatenate([np.clip(out, 0, 1), np.ones_like(lum)[..., None]], -1)


def shoes_texture(src):
    """shoes06 (blue and white trainers): the blue upper and laces to charcoal, the white midsole and trim kept."""
    rgb = src[..., :3]
    lum = rgb @ [0.2126, 0.7152, 0.0722]
    blue = smoothstep(0.02, 0.10, rgb[..., 2] - rgb[..., 0])
    yellow = smoothstep(0.05, 0.15, rgb[..., 0] - rgb[..., 2])
    dark = np.array([46, 48, 54]) / 255 * np.clip(lum / 0.3, 0.4, 2.0)[..., None]
    grey = lum[..., None] * np.ones(3)
    out = rgb * (1 - blue - yellow)[..., None] + dark * blue[..., None] + grey * yellow[..., None]
    return np.concatenate([np.clip(out, 0, 1), np.ones_like(lum)[..., None]], -1)


def beard_raster(body, size):
    dens, mask = rasterize(body["uvs"], body["beard"][body["tris"]][..., None], size)
    return dilate(dens, mask, 4)[0][..., 0]


def paint_beard(skin, body, shell_size=1024):
    """Dark beard on the skin texture (density from beard_density, with short strand streaks in the colour), and the
    beard shell's RGBA texture: solid wherever the density passes 0.5 (no holes), with a fine strand fringe at the
    edge only; the strands are in the colour."""
    rng = np.random.default_rng(11)
    dens = beard_raster(body, skin.shape[0])
    streak = lambda shape: (lambda n: (n + np.roll(n, 1, 0) + np.roll(n, 2, 0)) / 3)(rng.random(shape))
    strands = streak(dens.shape)
    colour = BEARD * (0.7 + 0.6 * strands)[..., None]
    sk = skin.copy()
    sk[..., :3] = sk[..., :3] * (1 - 0.9 * dens[..., None]) + colour * 0.9 * dens[..., None]
    dens = beard_raster(body, shell_size)
    strands = streak(dens.shape)
    alpha = (dens + 0.25 * (rng.random(dens.shape) - 0.5) > 0.5).astype(float)
    colour = BEARD * (0.7 + 0.6 * strands)[..., None]
    return sk, np.concatenate([colour * alpha[..., None], alpha[..., None]], -1)  # black where bare: small PNG


# ---------------------------------------------------------------- main
TEXTURES = {  # output name: (source under the system assets, downscale factor)
    "skin.jpg": ("skins/young_caucasian_male/young_lightskinned_male_diffuse.png", 1),
    "hair.png": ("hair/short01/short01_diffuse.png", 2), "brows.png": ("eyebrows/eyebrow009/eyebrow009.png", 2),
    "lashes.png": ("eyelashes/eyelashes01/eyelashes01.png", 2), "eyes.png": ("eyes/materials/brown_eye.png", 2),
    "shoes.jpg": ("clothes/shoes06/shoes06_diffuse.png", 2),
}


def compact(part, keep_face):
    """Drop faces, then the vertices nothing uses."""
    drop_faces(part, ~keep_face)
    used = np.unique(part["tris"])
    remap = -np.ones(len(part["verts"]), dtype=int)
    remap[used] = np.arange(len(used))
    for key in ("verts", "W", "beard", "hidden", "base"):
        if key in part:
            part[key] = part[key][used]
    part["tris"] = remap[part["tris"]]


def main(data, assets):
    import bpy  # noqa: F401  (images are read and written through Blender)
    OUT.mkdir(exist_ok=True)
    parts, J, order, scale = prepare(data, assets)
    body, outfit = parts["Body"], parts["Outfit"]

    # the shirt: outfit UV islands that are not the jeans (below the waist and inside the hips' width: legs, waistband,
    # belt)
    isl = uv_islands(outfit["uv_idx"])
    waist = (J["spine-4"][2] + J["spine-2"][2]) / 2
    centres = outfit["verts"][outfit["tris"]].mean(1)
    shirt_face = np.zeros(len(isl), bool)
    for lab in np.unique(isl):
        c = centres[isl == lab]
        shirt_face[isl == lab] = not (np.median(c[:, 2]) < waist and np.median(np.abs(c[:, 0])) < 1.4 * J["r-upper-leg"][0])
    shirt_px, cover = rasterize(outfit["uvs"], np.repeat(shirt_face[:, None, None], 3, 1).astype(float), 2048)
    on_shirt = shirt_px[..., 0] > 0.5
    shirt_px, _ = dilate(shirt_px, cover, 6)
    shirt_mask = shirt_px[..., 0] > 0.5
    src = lambda rel: load_image(Path(assets) / rel)
    suit = "clothes/male_casualsuit01/male_casualsuit01"
    cloth = outfit_texture(src(suit + "_diffuse.png"), src(suit + "_ao.png"), shirt_mask)

    roll_sleeves(body, outfit, J, plainest_patch(cloth, on_shirt, CUFF_PATCH))
    compact(body, ~body["hidden"][body["tris"]].all(1))  # faces wholly under clothes go
    parts["Beard"] = beard_shell(body)
    parts["Hair"] = head_apply.stock_hair(parts["Hair"], J)  # short01 shaped to his silhouettes
    parts.update(head_apply.head_parts_skinned(J, order, hair=False))  # the fitted glasses and lens

    # textures
    skin = skin_texture(src(TEXTURES["skin.jpg"][0]), src("skins/young_african_male/young_darkskinned_male_diffuse.png"))
    skin, beard = paint_beard(skin, body)
    skin = head_apply.composite_skin(skin)  # body toned to his photo neck, photo head and neck laid over it
    save_image(skin, OUT / "skin.jpg", 90)
    save_image(beard, OUT / "beard.png")
    save_image(shrink(cloth, 2), OUT / "outfit.jpg", 88)
    save_image(shrink(src(suit + "_normal.png"), 2), OUT / "outfit_normal.jpg", 92)
    for name, (rel_path, k) in TEXTURES.items():
        if name == "skin.jpg":
            continue
        img = src(rel_path)
        if name == "shoes.jpg":
            img = shoes_texture(img)
        elif name in ("hair.png", "brows.png", "lashes.png"):
            img = hair_texture(img, 1.0 if name == "hair.png" else 1.8)
        save_image(shrink(img, k), OUT / name, 88)
    head_apply.write_textures(OUT, stock_hair=True)  # short01 tinted to his hair colour; eyes and lashes toned

    # the head as its own mesh, cut from the body at a ring under the shirt collar, so a scanned or photo-fitted head
    # can replace Head (+ Beard, Hair, Brows, Lashes, Eyes, Glasses) later without touching the rig or the body
    collar = outfit["verts"][(np.abs(outfit["verts"][:, 0]) < 0.07) & (np.abs(outfit["verts"][:, 1]) < 0.09)]
    seam = collar[:, 2].max() - 0.01
    parts["Head"] = split_head(body, seam)
    # weights onto the avatar's bones, then everything into one npz
    bones = sorted(set(BONE_MAP.values()))
    out = {"bones": np.array(bones), "scale": scale}
    for name, p in parts.items():
        idx, w = map_weights(p["W"], order, bones)
        if "base" in p:  # Body and Head: each vertex's index in base.obj (the head fit and any later edit map by it)
            out[f"{name}_base_index"] = p["base"].astype(np.int32)
        out.update({f"{name}_verts": p["verts"].astype(np.float32), f"{name}_tris": p["tris"].astype(np.int32),
                    f"{name}_uvs": p["uvs"].astype(np.float32), f"{name}_joints": idx.astype(np.uint8),
                    f"{name}_weights": w.astype(np.float32)})
    for k, v in landmarks(parts["Head"], parts["Hair"], J).items():
        out[f"mark_{k}"] = np.asarray(v, dtype=np.float64)
    out["mark_seam_z"] = seam
    for k, v in J.items():
        out[f"joint_{k}"] = v
    np.savez_compressed(OUT / "avatar_mesh.npz", **out)
    skel = measure_skeleton(J)
    print("avatar.py constants (measured):")
    fmt = lambda v: f"({', '.join(f'{float(x):.4f}' for x in np.ravel(v))})"
    for k, v in skel.items():
        if k == "TRUNK":
            print(f"  {k} = {[(a, round(float(b), 4)) for a, b in v]}")
        elif k == "FINGERS":
            for name, (root, direction, lengths) in v.items():
                print(f"  FINGERS[{name!r}] = (Vector({fmt(root)}), Vector({fmt(direction)}), {fmt(lengths)})")
        else:
            print(f"  {k} = {fmt(v)}")
    for name, p in parts.items():
        print(f"  {name}: {len(p['verts'])} verts, {len(p['tris'])} tris")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    main(*args)
