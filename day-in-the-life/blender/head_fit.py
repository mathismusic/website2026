"""Krishna's head fitted to the selfie video, on the avatar's own MakeHuman base mesh (no seam to the body).

Run (plain Python, the dayinlife env: numpy, scipy, opencv, mediapipe; Blender is called for renders):
    python blender/head_frames.py <selfie.mov> <work>            # frames, MediaPipe landmarks, chosen frames
    python blender/head_fit.py <mpfb2 data dir> <makehuman system assets dir> <work> [steps...]
        steps (default all, in order): correspond fit texture hair glasses export verify

Outputs (assets_src/head/, read by head_apply.py, which avatar_prep.py calls):
    head_fit.npz     offsets of every base-mesh vertex (MakeHuman units, applied right after avatar_prep.shape),
                     the hair and glasses meshes (avatar rest frame, metres, rigid on the head bone), cameras, errors
    head_skin.png    the head's skin albedo in the base mesh's UV layout (2048^2, RGBA: alpha = painted head islands)
    hair.png         hair shell + card texture (RGBA)
    landmarks.npz    MediaPipe landmark -> base-mesh surface map (triangle, barycentric) found on renders of the base

Frames: the avatar frame is avatar_prep's (metres, Z-up, facing +Y, his left -X). The camera convention is OpenCV's
(x right, y down, z forward): x_cam = R X + t, pixel = K x_cam.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import avatar_prep as ap  # noqa: E402  (numpy-only at import)
import head_apply  # noqa: E402

head_apply.DISABLED = True  # avatar_prep.prepare applies head_fit.npz itself; the fit needs the unfitted shape

ROOT = HERE.parent
OUT = ROOT / "assets_src" / "head"
SOURCE = ROOT / "avatar_source"
W, H = 1080, 1920
# iPhone 16 Pro front camera, 24 mm (35 mm-equivalent, diagonal) in the video's metadata -> focal length in pixels
FOCAL = 24 / np.hypot(36, 24) * np.hypot(W, H)
N_BODY = 13380  # base-mesh vertices before the helpers (joint cubes, eye/tights/hair helpers)


def intrinsics(f=FOCAL, w=W, h=H):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def look_at(eye, target, up=(0, 0, 1.0)):
    """OpenCV world->camera (R, t) for a camera at `eye` looking at `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ eye


def project(K, R, t, X):
    x = X @ R.T + t
    return (x[:, :2] / x[:, 2:3]) * [K[0, 0], K[1, 1]] + K[:2, 2]


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


# ---------------------------------------------------------------- the base head (avatar_prep's shape, untouched)
def basis(data, assets):
    """avatar_prep's fitted body, before any head offsets: every base-mesh vertex in the avatar frame, the body faces,
    the proxies, joints, scale and the head/body seam height."""
    parts, J, order, scale = ap.prepare(data, assets)
    o = parts["Outfit"]["verts"]
    collar = o[(np.abs(o[:, 0]) < 0.07) & (np.abs(o[:, 1]) < 0.09)]
    base, base_uv, faces, groups = ap.read_obj(Path(data) / "3dobjs/base.obj")
    return {"parts": parts, "J": J, "scale": scale, "seam": collar[:, 2].max() - 0.01, "groups": groups,
            "data": str(data), "assets": str(assets),
            "faces": faces, "verts": parts["Body"]["verts"], "tris": parts["Body"]["tris"], "uvs": parts["Body"]["uvs"]}


def mh_to_avatar_linear(scale):
    """The linear part of MakeHuman base units -> avatar frame for the head and neck (avatar_prep poses the head with
    the identity, so it is TO_AVATAR times the height scale): d_avatar = A @ d_mh."""
    return ap.TO_AVATAR * scale


def head_tris(B, z_min=1.45):
    """Body triangles of the head and neck (all corners above z_min)."""
    v, t = B["verts"], B["tris"]
    return np.flatnonzero((v[t][..., 2] > z_min).all(1))


# ---------------------------------------------------------------- ray casting (numpy Moller-Trumbore)
def raycast(origins, dirs, V, T, chunk=256):
    """First hit of each ray on triangles T of vertices V: (triangle index or -1, barycentric (b1, b2), distance)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = b - a, c - a
    n = len(origins)
    tri, bary, dist = -np.ones(n, int), np.zeros((n, 2)), np.full(n, np.inf)
    for s in range(0, n, chunk):
        o, d = origins[s:s + chunk, None], dirs[s:s + chunk, None]
        p = np.cross(d, e2)
        det = (e1 * p).sum(-1)
        inv = 1 / np.where(np.abs(det) < 1e-14, np.nan, det)
        tv = o - a
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1)
        w = (d * q).sum(-1) * inv
        tt = (e2 * q).sum(-1) * inv
        ok = (u >= 0) & (w >= 0) & (u + w <= 1) & (tt > 1e-6)
        tt = np.where(ok, tt, np.inf)
        k = np.argmin(tt, 1)
        r = np.arange(len(k))
        hit = np.isfinite(tt[r, k])
        tri[s:s + chunk] = np.where(hit, k, -1)
        bary[s:s + chunk] = np.stack([u[r, k], w[r, k]], -1)
        dist[s:s + chunk] = tt[r, k]
    return tri, bary, dist


def surface_points(V, T, tri, bary):
    a, b, c = V[T[tri, 0]], V[T[tri, 1]], V[T[tri, 2]]
    return a + bary[:, :1] * (b - a) + bary[:, 1:] * (c - a)


def closest_on_mesh(points, V, T):
    """(triangle, barycentric (b1, b2)) of the closest surface point of each point (brute force over T)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    out_t, out_b = np.zeros(len(points), int), np.zeros((len(points), 2))
    for i, p in enumerate(points):
        # project onto each triangle's plane, clamp barycentrics (approximate but fine for near-surface points)
        e1, e2, d = b - a, c - a, p - a
        d00, d01, d11 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        d20, d21 = (d * e1).sum(1), (d * e2).sum(1)
        den = d00 * d11 - d01 * d01
        u = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        s = u + w
        u, w = np.where(s > 1, u / s, u), np.where(s > 1, w / s, w)
        q = a + u[:, None] * e1 + w[:, None] * e2
        k = np.argmin(((q - p) ** 2).sum(1))
        out_t[i], out_b[i] = k, (u[k], w[k])
    return out_t, out_b


# ---------------------------------------------------------------- Blender helper
def blender_render(spec, work, tag):
    path = Path(work) / f"render_{tag}.json"
    path.write_text(json.dumps(spec))
    subprocess.run(["blender", "-b", "--factory-startup", "-P", str(HERE / "head_render.py"), "--", str(path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def save_mesh(path, verts, tris, uvs=None):
    d = {"verts": np.asarray(verts, np.float64), "tris": np.asarray(tris, np.int32)}
    if uvs is not None:
        d["uvs"] = np.asarray(uvs, np.float32)
    np.savez(path, **d)
    return str(path)


# ---------------------------------------------------------------- step: landmark correspondence on the base head
def head_scene(B, verts=None, skin=None, extra=(), z_min=1.45, textures=None):
    """Mesh specs for head_render.py: the head skin (+ eyes, brows, lashes as avatar_prep fits them), written to the
    work dir. `verts` replaces the base vertices (a fitted head), `skin` the skin texture."""
    P = B["parts"]
    V = B["verts"] if verts is None else verts
    t = head_tris(B, z_min)
    work = B["work"]
    meshes = [{"npz": save_mesh(work / "m_head.npz", V, B["tris"][t], B["uvs"][t]), "name": "Head",
               "texture": str(skin or SOURCE / "skin.jpg"), "roughness": 0.55}]
    for name, tex, alpha in (("Eyes", "eyes.png", "MASK"), ("Brows", "brows.png", "MASK"), ("Lashes", "lashes.png", "MASK")):
        if name in B.get("skip", ()):
            continue
        p = P[name] if verts is None else B["fitted_parts"][name]
        meshes.append({"npz": save_mesh(work / f"m_{name}.npz", p["verts"], p["tris"], p["uvs"]), "name": name,
                       "texture": str((textures or {}).get(tex, SOURCE / tex)), "alpha": alpha, "double_sided": name != "Eyes",
                       "roughness": 0.2 if name == "Eyes" else 0.8})
    return meshes + list(extra)


CORR_VIEWS = [(0, 0), (0, -10), (12, -5), (-12, -5), (24, -5), (-24, -5), (0, 12)]  # (yaw, elevation) degrees


def corr_cameras(J, dist=0.42):
    target = np.array([0, 0.10, (J["l-eye"][2] + J["r-eye"][2]) / 2 - 0.01])
    cams = []
    for yaw, elev in CORR_VIEWS:
        y, e = np.radians(yaw), np.radians(elev)
        eye = target + dist * np.array([np.sin(y) * np.cos(e), np.cos(y) * np.cos(e), np.sin(e)])
        R, t = look_at(eye, target)
        cams.append({"name": f"corr_{yaw:+d}_{elev:+d}", "K": intrinsics().tolist(), "R": R.tolist(),
                     "t": t.tolist(), "size": [W, H]})
    return cams


def detect_landmarks(paths, work):
    """MediaPipe's 478 landmarks (px) on images; NaN where no face is found."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(
        model_asset_path=str(Path(work) / "models" / "face_landmarker.task")))
    out = []
    with vision.FaceLandmarker.create_from_options(opts) as det:
        for p in paths:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img.shape[2] == 4:  # transparent background -> white
                a = img[..., 3:] / 255.0
                img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
            h, w = img.shape[:2]
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[..., ::-1])))
            out.append(np.array([(q.x * w, q.y * h) for q in res.face_landmarks[0]]) if res.face_landmarks
                       else np.full((478, 2), np.nan))
    return np.array(out)


def correspond(B):
    """Where each MediaPipe landmark sits on the base head: render the base head (avatar_prep's own skin, eyes, brows,
    lashes) from several views, detect the landmarks on the renders, cast each back onto the mesh; per landmark the
    median of the hits from the views that see its surface squarely, snapped to the surface. Contour landmarks
    (MediaPipe's face oval) follow the silhouette, so they get a low weight in the fit (see FIT_WEIGHTS)."""
    work = B["work"]
    cams = corr_cameras(B["J"])
    # MakeHuman's own beardless skin: MediaPipe misplaces the lower-face landmarks under avatar_prep's painted beard
    skin = Path(B["assets"]) / "skins/young_caucasian_male/young_lightskinned_male_diffuse.png"
    blender_render({"out_dir": str(work / "corr"), "cameras": cams, "meshes": head_scene(B, skin=skin), "light": "even",
                    "samples": 16}, work, "corr")
    lms = detect_landmarks([work / "corr" / f"{c['name']}.png" for c in cams], work)
    V = B["verts"]
    t = head_tris(B)
    T = B["tris"][t]
    n_tri = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n_tri /= np.linalg.norm(n_tri, axis=1, keepdims=True)
    eyes = B["parts"]["Eyes"]  # occluders: a ray that meets an eyeball first did not land on skin
    VE, TE = np.concatenate([V, eyes["verts"]]), np.concatenate([T, eyes["tris"] + len(V)])
    hits = np.full((len(cams), 478, 3), np.nan)
    for v, (c, uv) in enumerate(zip(cams, lms)):
        if np.isnan(uv).any():
            print(f"  {c['name']}: no face found")
            continue
        K, R, tt = np.array(c["K"]), np.array(c["R"]), np.array(c["t"])
        C = -R.T @ tt
        rays = np.c_[(uv - K[:2, 2]) / K[0, 0], np.ones(len(uv))] @ R  # camera -> world directions
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        tri, bary, _ = raycast(np.repeat(C[None], len(uv), 0), rays, VE, TE)
        ok = (tri >= 0) & (tri < len(T))
        facing = np.zeros(len(uv), bool)
        facing[ok] = -(n_tri[tri[ok]] * rays[ok]).sum(1) > 0.35  # seen at < ~70 degrees from the normal
        p = surface_points(V, T, np.where(ok, tri, 0), bary)
        hits[v, facing] = p[facing]
        print(f"  {c['name']}: {facing.sum()} of 478 landmarks land on the head facing the camera")
    # robust per-landmark position: the median of the hits, then the mean of the hits within 6 mm of it
    med = np.nanmedian(hits, 0)
    near = np.linalg.norm(hits - med, axis=2) < 0.006
    n_views = near.sum(0)
    pos = np.where(n_views[:, None] > 0, np.nansum(np.where(near[..., None], hits, 0), 0) / np.maximum(n_views, 1)[:, None], np.nan)
    spread = np.sqrt(np.nansum(np.where(near, ((hits - pos) ** 2).sum(-1), 0), 0) / np.maximum(n_views, 1))
    valid = n_views >= 2
    tri, bary = closest_on_mesh(np.where(valid[:, None], pos, V[T[0, 0]]), V, T)
    np.savez(OUT / "landmarks.npz", tri=t[tri], bary=bary, spread=spread, n_views=n_views, valid=valid,
             render_landmarks=lms, view_names=np.array([c["name"] for c in cams]))
    print(f"  {valid.sum()} of 478 landmarks placed (>= 2 agreeing views); rms spread between views: median "
          f"{np.median(spread[valid]) * 1000:.1f} mm, 95% {np.percentile(spread[valid], 95) * 1000:.1f} mm")


# ---------------------------------------------------------------- step: shape fit
OVAL = [10, 21, 54, 58, 67, 93, 103, 109, 127, 132, 136, 148, 149, 150, 152, 162, 172, 176, 234, 251, 284, 288, 297,
        323, 332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454]
INNER_LIPS = [13, 14, 78, 80, 81, 82, 87, 88, 95, 178, 191, 308, 310, 311, 312, 317, 318, 324, 402, 415]
IRIS = list(range(468, 478))
IRIS_CENTRE = {"l": 473, "r": 468}  # MediaPipe's LEFT_IRIS is the subject's left eye (avatar -X)

# MakeHuman targets the fit may use: (name, decrease target or None, increase target). Paired left/right targets are
# summed (the fitted face stays symmetric); a decr/incr pair becomes one signed direction (incr - decr) / 2.
_LR = lambda cat, stem, lo, hi: (f"{cat}/{{s}}-{stem}-{lo}", f"{cat}/{{s}}-{stem}-{hi}")
FIT_TARGETS = (
    [(f"head/head-{n}", None) for n in ("oval", "round", "rectangular", "square", "triangular", "invertedtriangular",
                                         "diamond")]
    + [(f"head/head-{n}-decr", f"head/head-{n}-incr") for n in ("age", "fat", "scale-depth", "scale-horiz",
                                                                 "scale-vert", "back-scale-depth")]
    + [("forehead/forehead-nubian-decr", "forehead/forehead-nubian-incr"),
       ("forehead/forehead-scale-vert-decr", "forehead/forehead-scale-vert-incr"),
       ("forehead/forehead-temple-decr", "forehead/forehead-temple-incr"),
       ("forehead/forehead-trans-backward", "forehead/forehead-trans-forward"),
       ("eyebrows/eyebrows-angle-down", "eyebrows/eyebrows-angle-up"),
       ("eyebrows/eyebrows-trans-down", "eyebrows/eyebrows-trans-up"),
       ("eyebrows/eyebrows-trans-backward", "eyebrows/eyebrows-trans-forward")]
    + [_LR("eyes", s, lo, hi) for s, lo, hi in (("eye-trans", "down", "up"), ("eye-trans", "in", "out"),
                                                ("eye-scale", "decr", "incr"), ("eye-height1", "decr", "incr"),
                                                ("eye-height2", "decr", "incr"), ("eye-height3", "decr", "incr"),
                                                ("eye-push1", "in", "out"), ("eye-push2", "in", "out"),
                                                ("eye-corner1", "down", "up"), ("eye-corner2", "down", "up"),
                                                ("eye-bag", "decr", "incr"), ("eye-eyefold", "down", "up"),
                                                ("eye-epicanthus", "in", "out"))]
    + [(f"nose/nose-{a}", f"nose/nose-{b}") for a, b in (
        ("trans-down", "trans-up"), ("trans-backward", "trans-forward"), ("scale-vert-decr", "scale-vert-incr"),
        ("scale-horiz-decr", "scale-horiz-incr"), ("scale-depth-decr", "scale-depth-incr"),
        ("point-width-decr", "point-width-incr"), ("nostrils-width-decr", "nostrils-width-incr"),
        ("width1-decr", "width1-incr"), ("width2-decr", "width2-incr"), ("width3-decr", "width3-incr"),
        ("hump-decr", "hump-incr"), ("base-down", "base-up"), ("point-down", "point-up"),
        ("volume-decr", "volume-incr"), ("flaring-decr", "flaring-incr"), ("compression-compress", "compression-uncompress"),
        ("curve-concave", "curve-convex"), ("greek-decr", "greek-incr"), ("septumangle-decr", "septumangle-incr"),
        ("nostrils-angle-down", "nostrils-angle-up"))]
    + [(f"mouth/mouth-{a}", f"mouth/mouth-{b}") for a, b in (
        ("trans-down", "trans-up"), ("trans-backward", "trans-forward"), ("scale-horiz-decr", "scale-horiz-incr"),
        ("scale-vert-decr", "scale-vert-incr"), ("scale-depth-decr", "scale-depth-incr"),
        ("upperlip-height-decr", "upperlip-height-incr"), ("upperlip-width-decr", "upperlip-width-incr"),
        ("upperlip-volume-decr", "upperlip-volume-incr"), ("lowerlip-height-decr", "lowerlip-height-incr"),
        ("lowerlip-width-decr", "lowerlip-width-incr"), ("lowerlip-volume-decr", "lowerlip-volume-incr"),
        ("angles-down", "angles-up"), ("cupidsbow-decr", "cupidsbow-incr"), ("philtrum-volume-decr", "philtrum-volume-incr"),
        ("lowerlip-middle-down", "lowerlip-middle-up"), ("upperlip-middle-down", "upperlip-middle-up"),
        ("laugh-lines-in", "laugh-lines-out"))]
    + [(f"chin/chin-{a}", f"chin/chin-{b}") for a, b in (
        ("height-decr", "height-incr"), ("width-decr", "width-incr"), ("prominent-decr", "prominent-incr"),
        ("prognathism-decr", "prognathism-incr"), ("bones-decr", "bones-incr"), ("jaw-drop-decr", "jaw-drop-incr"))]
    + [("chin/chin-triangle", None)]
    + [_LR("cheek", s, lo, hi) for s, lo, hi in (("cheek-bones", "decr", "incr"), ("cheek-volume", "decr", "incr"),
                                                 ("cheek-inner", "decr", "incr"), ("cheek-trans", "down", "up"))]
)


def target_directions(data, A, n):
    """(K, n, 3) avatar-frame vertex deltas, one per FIT_TARGETS entry, and their names."""
    def load(name):
        out = np.zeros((n, 3))
        for side in ("l", "r") if "{s}" in name else (None,):
            idx, d = ap.read_target(Path(data) / "targets" / f"{name.format(s=side)}.target.gz")
            out[idx] += d
        return out @ A.T
    dirs, names = [], []
    for a, b in FIT_TARGETS:
        if b is None:  # a one-sided shape target
            dirs.append(load(a)), names.append(a)
        else:
            dirs.append((load(b) - load(a)) / 2), names.append(b)
    return np.array(dirs), names


def load_frames(work):
    sel = json.loads((OUT / "frames.json").read_text())["chosen"]
    z = np.load(Path(work) / "mediapipe.npz")
    return sel, z["landmarks"][[c["frame"] for c in sel], :, :2]


def eye_helper_groups(B):
    """Base-vertex indices of the eyeball helpers {"l": idx, "r": idx} (their means are the eyeball centres)."""
    out = {}
    for side in ("l", "r"):
        out[side] = np.unique([v for f, g in zip(B["faces"], B["groups"]) if g == f"helper-{side}-eye" for v, _ in f])
    return out


def landmark_matrix(B, lm_map, eyes):
    """Sparse-as-dense (478, n_verts) weights: landmark positions = M @ vertices (iris centres -> eyeball helper means)."""
    n = len(B["verts"])
    M = np.zeros((478, n))
    T = B["tris"][lm_map["tri"]]
    b1, b2 = lm_map["bary"][:, 0], lm_map["bary"][:, 1]
    for k, w in enumerate((1 - b1 - b2, b1, b2)):
        np.add.at(M, (np.arange(478), T[:, k]), w)
    for side, j in IRIS_CENTRE.items():
        M[j] = 0
        M[j, eyes[side]] = 1 / len(eyes[side])
    return M


def fit_weights(lm_map):
    w = np.where(lm_map["valid"], 1.0, 0.0)
    w[OVAL] *= 0.3
    w[INNER_LIPS] *= 0.5
    w[IRIS] = 0
    w[list(IRIS_CENTRE.values())] = 0.5  # eyeball centres: he looks at the phone (pupil ~ eyeball centre in 2D), but
    # at its screen, a few cm below the lens, so the pupils sit ~1-2 mm low: a light weight
    return w


def initial_poses(L0, uv, w, K):
    """Per frame (rotation vector, translation) of the landmarks L0 (head-centred coordinates) by PnP."""
    import cv2
    poses = []
    for u in uv:
        ok = w > 0
        _, r, t = cv2.solvePnP(L0[ok], u[ok], K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        poses.append(np.r_[r.ravel(), t.ravel()])
    return np.array(poses)


def reprojection(L, poses, uv, K):
    """(frames, 478, 2) projected landmark positions minus detections."""
    return np.array([project(K, rodrigues(p[:3]), p[3:], L) - u for p, u in zip(poses, uv)])


def solve_shape(L0, G, uv, w, K, poses0, reg, fit_shape=True, fit_focal=False):
    """Least squares over target weights alpha (K,), per-frame poses and optionally the focal length: landmarks
    L(alpha) = L0 + sum alpha_k G_k (head-centred coordinates). Residuals: sqrt(w_j) * pixel error (soft-l1 beyond
    3 px), plus reg * alpha_k. Returns (alpha, poses, K)."""
    from scipy.optimize import least_squares
    nk, nf = len(G) if fit_shape else 0, len(uv)
    sw = np.sqrt(w)[None, :, None]

    def unpack(x):
        Kx = K.copy()
        if fit_focal:
            Kx[0, 0] = Kx[1, 1] = x[-1] * 1000
        return x[:nk], x[nk:nk + nf * 6].reshape(nf, 6), Kx

    def res(x):
        a, poses, Kx = unpack(x)
        L = L0 + np.tensordot(a, G[:nk], 1)
        return np.r_[(reprojection(L, poses, uv, Kx) * sw).ravel(), reg * a]
    x0 = np.r_[np.zeros(nk), poses0.ravel(), [K[0, 0] / 1000] if fit_focal else []]
    lb = np.r_[np.full(nk, -1.0), np.full(nf * 6, -np.inf), [0.8] if fit_focal else []]
    ub = np.r_[np.full(nk, 1.0), np.full(nf * 6, np.inf), [2.0] if fit_focal else []]
    sol = least_squares(res, x0, bounds=(lb, ub), loss=LOSS, f_scale=F_SCALE, x_scale="jac", max_nfev=300)
    a, poses, Kx = unpack(sol.x)
    return (a if fit_shape else np.zeros(len(G))), poses, Kx


def errors_px(L, poses, uv, K, w):
    e = np.linalg.norm(reprojection(L, poses, uv, K), axis=2)
    use = w > 0
    return e[:, use].mean(1), np.median(e[:, use], 1), np.percentile(e[:, use], 95, axis=1)


def procrustes(X, Y, w):
    """Rotation R and translation t minimising sum w |R X + t - Y|^2."""
    w = w / w.sum()
    mx, my = w @ X, w @ Y
    U, _, Vt = np.linalg.svd(((X - mx) * w[:, None]).T @ (Y - my))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, my - R @ mx


def triangulate_residuals(L, poses, uv, K, w, damping=1e7, iters=3):
    """Per landmark the 3D correction d (head-centred frame, m) minimising
    sum_frames w |project(L + d) - uv|^2 + damping |d|^2 (Gauss-Newton). Pixels vs metres: one frame gives about
    (f / depth)^2 ~ 1e7 px^2/m^2 per lateral direction, so damping 1e7 is light where several views agree and holds
    back the depth that only the turned views see."""
    d = np.zeros_like(L)
    for _ in range(iters):
        JtJ = np.zeros((len(L), 3, 3)) + damping * np.eye(3)
        Jtr = -damping * d
        for p, u in zip(poses, uv):
            R, t = rodrigues(p[:3]), p[3:]
            x = (L + d) @ R.T + t
            z = x[:, 2:3]
            r = x[:, :2] / z * K[0, 0] + K[:2, 2] - u
            # d(pixel)/d(x_cam) = f/z [[1, 0, -x/z], [0, 1, -y/z]]; times R for d(pixel)/d(point)
            Jc = np.zeros((len(L), 2, 3))
            Jc[:, 0, 0] = Jc[:, 1, 1] = K[0, 0] / z[:, 0]
            Jc[:, :, 2] = -K[0, 0] * x[:, :2] / z ** 2
            J = Jc @ R
            JtJ += w[:, None, None] * np.einsum("nki,nkj->nij", J, J)
            Jtr -= w[:, None] * np.einsum("nki,nk->ni", J, r)
        d = d + np.linalg.solve(JtJ, Jtr[..., None])[..., 0]
    return d


def rbf_field(centres, values, points, sigma=0.015, ridge=0.05):
    """Gaussian RBF interpolation of vector values at centres, evaluated at points (ridge-regularised, so noisy
    neighbouring values are averaged rather than interpolated exactly)."""
    def phi(a, b):
        return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * sigma ** 2))
    coef = np.linalg.solve(phi(centres, centres) + ridge * np.eye(len(centres)), values)
    out = np.zeros((len(points), values.shape[1]))
    for s in range(0, len(points), 4096):
        out[s:s + 4096] = phi(points[s:s + 4096], centres) @ coef
    return out


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def offset_mask(V, lm_pts, rig_joint_verts):
    """1 over the face the landmarks cover, fading to 0 within 1-4 cm of the nearest landmark (scalp, back of the
    head, ears' backs) and below the jaw toward the neck base (z 1.53 -> 1.57 m), 0 on the joint cubes the rig uses
    (avatar.py checks its skeleton against them)."""
    d = np.full(len(V), np.inf)
    for s in range(0, len(V), 4096):
        d[s:s + 4096] = np.sqrt(((V[s:s + 4096, None] - lm_pts[None]) ** 2).sum(-1)).min(1)
    m = smoothstep(0.04, 0.01, d) * smoothstep(1.53, 1.57, V[:, 2])
    m[rig_joint_verts] = 0
    return m


def rig_joint_vertices(B, data):
    order, _ = ap.read_rig(Path(data) / "rigs/standard/rig.game_engine.json",
                           Path(data) / "rigs/standard/weights.game_engine.json", len(B["verts"]))
    used = {h for _, _, h, t in order} | {t for _, _, h, t in order}
    return np.unique([v for f, g in zip(B["faces"], B["groups"]) if g in used for v, _ in f])


LOSS, F_SCALE = "soft_l1", 15.0  # robust beyond 15 px (a 3 px scale made the fit ignore the lower face)
HEAD_CENTRE = np.array([0, 0.08, 1.70])  # the head-centred frame the fit works in (avatar frame minus this)


def fit(B, data, reg=3.0, rounds=2, roles=None):
    """Shape fit: (1) per-frame rigid poses of the base head, (2) MakeHuman face targets + poses by least squares,
    (3) the rigid part removed again (the poses absorb it), (4) `rounds` x [landmark residuals triangulated in 3D ->
    a smooth RBF field over the vertices -> poses re-solved]. The offsets are masked to the face (see offset_mask).
    Returns the offsets (avatar frame, m, every base vertex), poses, camera and error tables."""
    work = B["work"]
    lm = dict(np.load(OUT / "landmarks.npz"))
    M = landmark_matrix(B, lm, eye_helper_groups(B))
    w = fit_weights(lm)
    sel, uv = load_frames(work)
    if roles is not None:
        keep = [i for i, c in enumerate(sel) if c["role"] in roles]
        sel, uv = [sel[i] for i in keep], uv[keep]
    K = intrinsics()
    V = B["verts"]
    L0 = M @ V - HEAD_CENTRE
    dirs, names = target_directions(data, mh_to_avatar_linear(B["scale"]), len(V))
    G = np.einsum("jn,knd->kjd", M, dirs)
    _, poses_rigid, _ = solve_shape(L0, G, uv, w, K, initial_poses(L0, uv, w, K), 0, fit_shape=False)
    err = {"rigid": errors_px(L0, poses_rigid, uv, K, w)}
    alpha, poses, _ = solve_shape(L0, G, uv, w, K, poses_rigid, reg)
    off = np.tensordot(alpha, dirs, 1)
    err["targets"] = errors_px(M @ (V + off) - HEAD_CENTRE, poses, uv, K, w)
    face = w > 0
    R, t = procrustes((M @ (V + off))[face], (M @ V)[face], w[face])
    off = (V + off) @ R.T + t - V
    mask = offset_mask(V, (M @ V)[face & ~np.isin(np.arange(478), IRIS)], rig_joint_vertices(B, data))
    off *= mask[:, None]
    # no residual field from the iris centres (they follow the gaze, not the skin) nor from the face oval (MediaPipe
    # puts it on the silhouette, which slides over the skin as the head turns; the targets fit it at low weight)
    use = face & ~np.isin(np.arange(478), IRIS + OVAL)
    for _ in range(rounds):
        L = M @ (V + off) - HEAD_CENTRE
        _, poses, _ = solve_shape(L, G, uv, w, K, poses, 0, fit_shape=False)
        d = triangulate_residuals(L[use], poses, uv[:, use], K, w[use])
        off = off + mask[:, None] * rbf_field(L[use] + HEAD_CENTRE, d, V + off)
    L = M @ (V + off) - HEAD_CENTRE
    _, poses, _ = solve_shape(L, G, uv, w, K, poses, 0, fit_shape=False)
    # the eyeballs: the iris centres, triangulated over the frames (he looks at the phone, so each pupil ray passes
    # near its eyeball centre), sit ~3-4 mm further apart than the fitted eyeball helpers; move the eyeballs (and
    # their joints) sideways to them, symmetrically. Height and depth stay as fitted (the gaze is a few degrees
    # below the lens, which biases the vertical; the depth is weakly seen).
    eyes = eye_helper_groups(B)
    j = list(IRIS_CENTRE.values())
    d = triangulate_residuals(L[j], poses, uv[:, j], K, np.ones(2), damping=1e5)
    shift = (abs(L[473, 0] + d[0, 0]) + abs(L[468, 0] + d[1, 0])) / 2 - (abs(L[473, 0]) + abs(L[468, 0])) / 2
    eye_shift = {}
    for side, sx in (("l", -1), ("r", 1)):
        idx = np.r_[eyes[side], [v for f, g in zip(B["faces"], B["groups"]) if g == f"joint-{side}-eye" for v, _ in f]]
        off[np.unique(idx), 0] += sx * shift
        eye_shift[side] = sx * shift
    L = M @ (V + off) - HEAD_CENTRE
    _, poses, _ = solve_shape(L, G, uv, w, K, poses, 0, fit_shape=False)
    err["final"] = errors_px(L, poses, uv, K, w)
    return {"offsets": off, "poses": poses, "K": K, "alpha": alpha, "target_names": names, "errors": err,
            "frames": sel, "mask": mask, "M": M, "w": w, "uv": uv, "eye_shift": shift}


def offsets_to_mh(off, scale):
    """Avatar-frame offsets (m) -> MakeHuman base units (the inverse of mh_to_avatar_linear)."""
    return off @ np.linalg.inv(mh_to_avatar_linear(scale)).T


def prepare_fitted(data, assets, off_mh):
    """avatar_prep.prepare with the offsets added right after shape(), exactly as head_apply wires it in."""
    orig = ap.shape
    ap.shape = lambda *a, **k: orig(*a, **k) + off_mh
    try:
        return ap.prepare(data, assets)
    finally:
        ap.shape = orig


def view_cameras(target, views, dist=0.6, f=None, size=(800, 1000)):
    """Turntable-style cameras round `target`: views = [(name, yaw deg (+ = from his right, +X), elevation deg)]."""
    w, h = size
    f = f or 2.2 * w
    cams = []
    for name, yaw, elev in views:
        y, e = np.radians(yaw), np.radians(elev)
        eye = target + dist * np.array([np.sin(y) * np.cos(e), np.cos(y) * np.cos(e), np.sin(e)])
        R, t = look_at(eye, target)
        cams.append({"name": name, "K": intrinsics(f, w, h).tolist(), "R": R.tolist(), "t": t.tolist(), "size": [w, h]})
    return cams


def frame_cameras(poses, K, frames, prefix=""):
    """head_render cameras for the solved frames (poses map head-centred points: x_cam = R (X - HEAD_CENTRE) + t)."""
    cams = []
    for p, c in zip(poses, frames):
        R = rodrigues(p[:3])
        cams.append({"name": f"{prefix}f{c['frame']:03d}", "K": K.tolist(), "R": R.tolist(),
                     "t": (p[3:] - R @ HEAD_CENTRE).tolist(), "size": [W, H]})
    return cams


# ---------------------------------------------------------------- the whole pipeline
def ears(V):
    """Widest base-body vertices in a 3 cm band at the eyes' height (the ears), as avatar_prep.landmarks finds them."""
    return V[:N_BODY][np.argmin(V[:N_BODY, 0])], V[:N_BODY][np.argmax(V[:N_BODY, 0])]


def write_png(path, rgba_bottom_up):
    """RGBA float image whose rows run from v = 0 up (Blender's order) -> 8-bit PNG (rows top-down)."""
    import cv2
    img = (np.clip(rgba_bottom_up, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def main(data, assets, work, steps=("fit", "verify")):
    import cv2
    import head_glasses as hg
    import head_hair as hh
    import head_texture as ht
    work = Path(work)
    log = print
    B = basis(data, assets)
    B["work"] = work
    if "correspond" in steps or not (OUT / "landmarks.npz").exists():
        log("correspondence: MediaPipe on renders of the base head")
        correspond(B)
    log("shape fit")
    R = fit(B, data)
    for k, (mean, med, p95) in R["errors"].items():
        log(f"  reprojection {k:8s} mean px per frame {np.round(mean, 2).tolist()}")
    off_mh = offsets_to_mh(R["offsets"], B["scale"])
    parts, J, _, scale = prepare_fitted(data, assets, off_mh)
    assert abs(scale - B["scale"]) < 1e-9, "the fitted head changed avatar_prep's height scale"
    V = parts["Body"]["verts"]
    eyes = eye_helper_groups(B)
    eye_l, eye_r = V[eyes["l"]].mean(0), V[eyes["r"]].mean(0)
    band = V[:N_BODY][np.abs(V[:N_BODY, 2] - eye_l[2]) < 0.015]
    ear_l, ear_r = ears(band)
    sel, lms = R["frames"], load_frames(work)[1]
    cams = frame_cameras(R["poses"], R["K"], sel)
    imgs = [cv2.imread(str(work / "frames" / f"f{c['frame']:03d}.jpg")) for c in sel]
    segs = [cv2.imread(str(work / "seg" / f"f{c['frame']:03d}.png")) for c in sel]

    log("glasses fit")
    frontal = [i for i, c in enumerate(sel) if c["role"] == "front"]
    gparams, gscore = hg.fit(imgs, lms, segs, cams, eye_l, eye_r, frontal)
    gmesh = hg.mesh(gparams, eye_l, eye_r, ear_l, ear_r)

    log("skin texture")
    tex = [i for i, c in enumerate(sel) if c["rank"] == 0 and c["role"] != "down"]
    base_skin = cv2.imread(str(SOURCE / "skin.jpg"))[::-1, :, ::-1].astype(np.float32) / 255
    lm_map = np.load(OUT / "landmarks.npz")
    skin, tstats, _ = ht.build(V, B["tris"], B["uvs"], head_tris(B), lm_map["tri"][4], parts["Eyes"],
                               [cams[i] for i in tex], [sel[i]["frame"] for i in tex], [sel[i]["role"] for i in tex],
                               (gparams, eye_l, eye_r, ear_l, ear_r), base_skin, work / "seg", work / "frames",
                               [lms[i] for i in tex], scalp_score, ap.SKIN_TARGET, probe_centres(R["M"] @ V),
                               log=log)
    write_png(OUT / "head_skin.png", skin)
    probes = tstats.pop("probes")  # texel (PNG row, column) of the chin, cheek and neck probes, for the tests
    sh = tstats["sh"]
    L = np.asarray(sh["light_dir_cam"]) @ np.asarray(cams[[c["frame"] for c in sel].index(14)]["R"])
    sh["light_dir_avatar_in_frame14"] = L.round(3).tolist()  # where the light is, relative to his frontal head pose
    log(f"  dominant light, avatar axes in the frontal frame (toward the light): {np.round(L, 2).tolist()}, "
        f"elevation {np.degrees(np.arcsin(np.clip(L[2], -1, 1))):.0f} deg")

    log("hair")
    lin = [ht.srgb_to_linear(im[..., ::-1].astype(np.float32) / 255) for im in imgs]
    # the hair colour comes from every role's best frame (the looking-down one shows the top), at the skin's gains
    hair_idx = [i for i, c in enumerate(sel) if c["rank"] == 0]
    gains = [np.array(tstats["gains"][tex.index(i)]) if i in tex else np.ones(3) for i in hair_idx]
    hv, htri, huv, atlas, hstats, hgrid = hh.build(V, B["tris"][head_tris(B, 1.55)], cams,
                                           [s.astype(np.float32) / 255 for s in segs], lin, hair_idx,
                                           tstats["exposure"], gains, raycast, log=log)
    cv2.imwrite(str(OUT / "head_hair.png"), cv2.cvtColor((np.clip(atlas, 0, 1) * 255 + 0.5).astype(np.uint8),
                                                          cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])

    log("export")
    gv = np.vstack([gmesh["frame_green"][0], gmesh["frame_grey"][0]])
    gt = np.vstack([gmesh["frame_green"][1], gmesh["frame_grey"][1] + len(gmesh["frame_green"][0])])
    gmat = np.r_[np.zeros(len(gmesh["frame_green"][1]), np.int8), np.ones(len(gmesh["frame_grey"][1]), np.int8)]
    E = R["errors"]
    np.savez_compressed(
        OUT / "head_fit.npz",
        offsets_mh=off_mh.astype(np.float32), offsets_m=R["offsets"].astype(np.float32), scale=B["scale"],
        basis_verts_m=B["verts"].astype(np.float32), basis_tris=B["tris"].astype(np.int32),
        rig_joint_vertices=rig_joint_vertices(B, data).astype(np.int32), seam_z=B["seam"],
        head_joint=np.asarray(J["head"]), eye_l=eye_l, eye_r=eye_r,
        hair_verts=hv.astype(np.float32), hair_tris=htri.astype(np.int32), hair_uvs=huv.astype(np.float32),
        glasses_verts=gv.astype(np.float32), glasses_tris=gt.astype(np.int32), glasses_material=gmat,
        glasses_colours=np.array([hg.GREEN, hg.GREY]), glasseslens_verts=gmesh["lens"][0].astype(np.float32),
        glasseslens_tris=gmesh["lens"][1].astype(np.int32), glasses_params=gparams,
        body_gain=np.array(tstats["body_gain"]), hair_colour_srgb=np.array(hstats["colour_srgb"]),
        probe_chin=probes["chin"], probe_cheek=probes["cheek"], probe_neck=probes["neck"],
        chin_cheek_photo=tstats["chin_cheek_photo"],
        hair_grid_c=hgrid["c"], hair_grid_rs=np.where(np.isfinite(hgrid["rs"]), hgrid["rs"], -1.0),
        hair_grid_h=hgrid["h"], hair_grid_region=hgrid["region"], hair_grid_hull=hgrid["hull"],
        sil_roi=silhouette_rois(lms), sil_points=photo_outlines(segs, silhouette_rois(lms))[0],
        sil_counts=photo_outlines(segs, silhouette_rois(lms))[1],
        K=R["K"], poses=R["poses"], frames=np.array([c["frame"] for c in sel]),
        err_rigid=np.array(E["rigid"]), err_targets=np.array(E["targets"]), err_final=np.array(E["final"]),
        target_names=np.array(R["target_names"]), target_weights=R["alpha"], eye_shift=R["eye_shift"])
    report = {
        "frames": sel, "focal_px": float(R["K"][0, 0]),
        "reprojection_px": {k: {"mean": np.round(v[0], 2).tolist(), "median": np.round(v[1], 2).tolist(),
                                "p95": np.round(v[2], 2).tolist()} for k, v in E.items()},
        "max_offset_mm": float(np.linalg.norm(R["offsets"], axis=1).max() * 1000),
        "ipd_mm": float(np.linalg.norm(eye_l - eye_r) * 1000), "eye_shift_mm": float(R["eye_shift"] * 1000),
        "top_targets": [(R["target_names"][k], round(float(R["alpha"][k]), 3)) for k in np.argsort(-np.abs(R["alpha"]))[:15]],
        "glasses": {"params": dict(zip(hg.NAMES, np.round(gparams, 4).tolist())), "scores": gscore},
        "texture": tstats, "hair": hstats,
    }
    report["stock_hair"] = stock_hair_check(data, assets, off_mh, cams, log)
    (OUT / "fit_report.json").write_text(json.dumps(report, indent=1, default=float))
    if "verify" in steps:
        verify(B, parts, work, R, skin, (gmesh, gparams))
    return report


def silhouette_rois(lms):
    """Per frame the region whose silhouette is the head's outline: above the brows, within 0.9 face widths of the
    face's centre. (frames, 4) int: x0, x1, y1 (rows 0..y1)."""
    out = []
    for lm in lms:
        x0, x1 = lm[:, 0].min(), lm[:, 0].max()
        cx, w = (x0 + x1) / 2, x1 - x0
        out.append([max(int(cx - 0.9 * w), 0), min(int(cx + 0.9 * w), W), int(lm[[105, 334, 66, 296]][:, 1].mean())])
    return np.array(out)


def outline_points(mask):
    """Boundary pixels (x, y) of a binary mask, the bottom row (the ROI's cut) excluded."""
    import cv2
    m = mask.astype(np.uint8)
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    edge[-1] = 0
    ys, xs = np.nonzero(edge)
    return np.stack([xs, ys], 1)


def photo_outlines(segs, rois):
    """The person's silhouette outline (hair or skin, the segmenter) inside each frame's ROI, as int16 points in
    image pixels, concatenated, with per-frame counts."""
    pts, counts = [], []
    for sg, (x0, x1, y1) in zip(segs, rois):
        person = sg.astype(np.float32).sum(-1) / 255 > 0.5
        p = outline_points(person[:y1, x0:x1]) + [x0, 0]
        pts.append(p), counts.append(len(p))
    return np.concatenate(pts).astype(np.int16), np.array(counts)


def model_mask(meshes, cam):
    """Binary image of the meshes [(verts, tris)] projected by cam, every triangle filled (alpha-cut card gaps count
    as covered)."""
    import cv2
    m = np.zeros((H, W), np.uint8)
    K, R, t = np.asarray(cam["K"]), np.asarray(cam["R"]), np.asarray(cam["t"])
    for V, T in meshes:
        x = V @ R.T + t
        uv = np.round(x[:, :2] / x[:, 2:3] * K[0, 0] + K[:2, 2]).astype(np.int32)
        for tri in uv[T]:
            cv2.fillConvexPoly(m, tri, 1)
    return m.astype(bool)


def outline_error(meshes, cams, rois, outline_pts, outline_counts):
    """Per frame, the symmetric mean distance (px) between the projected meshes' outline and the photo silhouette's
    outline, inside the frame's ROI (above the brows): the mean of (photo outline -> nearest model outline) and
    (model outline -> nearest photo outline)."""
    import cv2
    errs, start = [], 0
    for cam, (x0, x1, y1), n in zip(cams, rois, outline_counts):
        photo = outline_pts[start:start + n].astype(int) - [x0, 0]
        start += n
        model = outline_points(model_mask(meshes, cam)[:y1, x0:x1])
        if not len(model) or not len(photo):
            errs.append(np.nan)
            continue
        canvas = np.ones((y1, x1 - x0), np.uint8)
        canvas[model[:, 1], model[:, 0]] = 0
        d_model = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
        canvas = np.ones((y1, x1 - x0), np.uint8)
        canvas[photo[:, 1], photo[:, 0]] = 0
        d_photo = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
        errs.append(0.5 * (d_model[photo[:, 1], photo[:, 0]].mean() + d_photo[model[:, 1], model[:, 0]].mean()))
    return np.array(errs)


def stock_hair_check(data, assets, off_mh, cams, log=print):
    """The stock hair head_apply.STOCK_HAIR as avatar_prep fits it to the fitted head (saved as
    stock_hair_input.npz for the tests), adapted by head_apply.stock_hair; their silhouette errors against the
    photos (outline_error, px per frame) and the fitted shell's for comparison."""
    d = np.load(OUT / "head_fit.npz")
    orig = dict(ap.PROXIES)
    ap.PROXIES["Hair"] = f"hair/{head_apply.STOCK_HAIR}/{head_apply.STOCK_HAIR}.mhclo"
    try:
        parts, J, _, _ = prepare_fitted(data, assets, off_mh)
    finally:
        ap.PROXIES.clear()
        ap.PROXIES.update(orig)
    hair = parts["Hair"]
    np.savez_compressed(OUT / "stock_hair_input.npz", verts=hair["verts"].astype(np.float32),
                        tris=hair["tris"].astype(np.int32), uvs=hair["uvs"].astype(np.float32))
    fitted = head_apply.stock_hair(hair, J, d)
    V, T = d["basis_verts_m"].astype(float) + d["offsets_m"], d["basis_tris"]
    head = (V, T[(V[T][..., 2] > 1.5).all(1)])
    sil = (d["sil_roi"], d["sil_points"], d["sil_counts"])
    out = {"name": head_apply.STOCK_HAIR}
    for k, mesh in (("stock", (hair["verts"], hair["tris"])), ("fitted", (fitted["verts"], hair["tris"])),
                    ("shell", (d["hair_verts"], d["hair_tris"]))):
        out[k] = np.round(outline_error([head, mesh], cams, *sil).astype(float), 1).tolist()
        log(f"  {head_apply.STOCK_HAIR} {k:6s} outline error px per frame {out[k]} mean {np.nanmean(out[k]):.1f}")
    return out


def probe_centres(L):
    """Where the cheek and chin luminances are compared, on the fitted face from its landmarks L (478, 3): the chin
    between the lower lip and the chin tip (MediaPipe 17 and 152), the cheeks below the eyes (50, 280)."""
    return {"chin": [0.7 * L[17] + 0.3 * L[152]], "cheek": [L[50], L[280]]}


def scalp_score(P):
    """How surely a head point is under the hair (for filling unseen texels): above the ear tops, or behind the ears
    above the nape hairline; the forehead below the hairline is skin."""
    above = smoothstep(1.715, 1.735, P[:, 2])
    behind = smoothstep(0.03, 0.0, P[:, 1]) * smoothstep(1.63, 1.66, P[:, 2])
    forehead = smoothstep(0.10, 0.12, P[:, 1]) * smoothstep(1.80, 1.77, P[:, 2])
    return np.clip(np.maximum(above, behind) * (1 - forehead), 0, 1)


def verify(B, parts, work, R, skin, glasses):
    """Renders (in <work>/renders): the fitted head (photo skin, eyes, lashes, hair, glasses) from each chosen
    frame's solved camera beside the frame and a 50% blend, and a turntable (front, 3/4s, profiles, back, top)."""
    import cv2
    import head_glasses as hg
    out = work / "renders"
    out.mkdir(exist_ok=True)
    import head_apply
    import head_texture as ht
    # what avatar_prep will produce: head_apply.composite_skin over its skin.jpg, eyes and lashes toned
    base = cv2.imread(str(SOURCE / "skin.jpg"))[::-1, :, ::-1].astype(np.float32) / 255
    gain = np.load(OUT / "head_fit.npz")["body_gain"]
    a = skin[..., 3:]
    comp = ht.linear_to_srgb(ht.srgb_to_linear(base) * gain) * (1 - a) + skin[..., :3] * a
    cv2.imwrite(str(work / "skin_composite.jpg"), (comp[::-1, :, ::-1] * 255 + 0.5).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 93])
    tex = {}
    for name, fn in (("eyes.png", head_apply.tone_eyes), ("lashes.png", head_apply.tone_lashes)):
        img = cv2.imread(str(SOURCE / name), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]].astype(np.float32) / 255
        cv2.imwrite(str(work / name), (np.clip(fn(img), 0, 1)[..., [2, 1, 0, 3]] * 255 + 0.5).astype(np.uint8))
        tex[name] = work / name
    B2 = dict(B)
    B2["fitted_parts"], B2["skip"] = parts, ("Brows",)
    gmesh, _ = glasses
    extra = [{"npz": str(OUT / "_hair_tmp.npz"), "name": "Hair", "texture": str(OUT / "head_hair.png"), "alpha": "MASK",
              "double_sided": True, "roughness": 0.8}]
    d = np.load(OUT / "head_fit.npz")
    save_mesh(OUT / "_hair_tmp.npz", d["hair_verts"], d["hair_tris"], d["hair_uvs"])
    for k, col in (("frame_green", hg.GREEN), ("frame_grey", hg.GREY)):
        extra.append({"npz": save_mesh(work / f"m_{k}.npz", *gmesh[k]), "name": k, "color": list(col),
                      "roughness": 0.35, "metallic": 0.8})
    extra.append({"npz": save_mesh(work / "m_lens.npz", *gmesh["lens"]), "name": "lens", "color": [0.5, 0.55, 0.6],
                  "roughness": 0.15, "alpha": "BLEND", "alpha_value": 0.05, "double_sided": True, "smooth": False})
    meshes = head_scene(B2, verts=parts["Body"]["verts"], skin=work / "skin_composite.jpg", z_min=1.40, extra=extra,
                        textures=tex)
    cams = frame_cameras(R["poses"], R["K"], R["frames"], "cmp_")
    blender_render({"out_dir": str(out), "cameras": cams, "meshes": meshes, "light": "even", "transparent": True,
                    "samples": 32}, work, "verify_frames")
    for c in cams:
        fr = cv2.imread(str(work / "frames" / f"{c['name'][4:]}.jpg"))
        rn = cv2.imread(str(out / f"{c['name']}.png"), cv2.IMREAD_UNCHANGED)
        al = rn[..., 3:] / 255.0
        rend = (fr * (1 - al) + rn[..., :3] * al).astype(np.uint8)
        ys, xs = np.nonzero(al[..., 0] > 0.5)
        y0, x0, x1 = max(ys.min() - 40, 0), max(xs.min() - 40, 0), min(xs.max() + 40, W)
        y1 = min(ys.max(), y0 + int(1.3 * (x1 - x0)), H)
        tiles = [im[y0:y1, x0:x1] for im in (fr, rend, ((fr.astype(float) + rend) / 2).astype(np.uint8))]
        cv2.imwrite(str(out / f"{c['name']}_side_by_side.jpg"), np.concatenate(tiles, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    views = [("turn_front", 0, 5), ("turn_q_left", -40, 5), ("turn_profile_left", -90, 5), ("turn_q_right", 40, 5),
             ("turn_profile_right", 90, 5), ("turn_back", 180, 10), ("turn_top", 0, 55)]
    tcams = view_cameras(np.array([0, 0.05, 1.73]), views, dist=0.75, size=(700, 800))
    blender_render({"out_dir": str(out), "cameras": tcams, "meshes": meshes, "light": "studio",
                    "view_transform": "Khronos PBR Neutral", "samples": 48}, work, "verify_turn")
    ims = [cv2.imread(str(out / f"{v[0]}.png")) for v in views] + [np.full((800, 700, 3), 255, np.uint8)]
    cv2.imwrite(str(out / "turntable.jpg"), np.concatenate([np.concatenate(ims[:4], 1), np.concatenate(ims[4:], 1)], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUT / "_hair_tmp.npz").unlink()


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(a[0], a[1], a[2], tuple(a[3:]) or ("fit", "verify"))
