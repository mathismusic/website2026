"""Krishna's spectacles for the head fit: a parametric 3D model of his frames, fitted to the selfie frames (with the
head poses head_fit solved), used to (1) mask the frames out of the photos before they are projected onto the skin
and (2) build the glasses mesh.

His frames (from the video): thin metal "navigator" shape, per lens a wide rectangle whose top-inner corner is cut
by a diagonal down to a short low bridge, rounded bottom corners, the inner edge slanting out toward the bottom; a
straight top bar above the bridge from one lens top to the other (the double bridge); green upper rims and bars,
thin grey lower rims; temples from the outer top corners back over the ears.

Coordinates: the avatar rest frame (metres, Z-up, facing +Y, his left -X); lens-local 2D coordinates are (x out
toward the temple, z up) about the lens centre.
"""
import numpy as np

# parameter vector (metres / degrees): lens centres at (+-cx, eyes.y + dy, eye.z + cz), lens size w x h, the cut
# top-inner corner (chamfer_x across, chamfer_z down), the inner edge's outward slant at the bottom, the bottom
# corners' radius, pantoscopic tilt and wrap, the top bar's height above the lens tops and where along the top it meets
NAMES = ["cx", "cz", "dy", "w", "h", "chamfer_x", "chamfer_z", "inner_slant", "corner", "tilt", "wrap",
         "bar_dz", "bar_at"]
RIM_TOP, RIM_LOW, TEMPLE_R = 0.0009, 0.0006, 0.0008      # tube radii (m)
GREEN = (0.10, 0.17, 0.11)   # linear RGB, greenish-grey metal (upper rims, bars, temples)
GREY = (0.16, 0.16, 0.15)    # lower rims


def unit(v):
    return v / np.linalg.norm(v)


def _arc(c, r, a0, a1, n=5):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def lens_outline_2d(p):
    """Closed lens outline in lens-local (x out, z up) coordinates, plus the index ranges of its upper part (top
    edge + chamfer) and lower part. Starts at the outer top corner and runs inward along the top."""
    a, b = p["w"] / 2, p["h"] / 2
    r = p["corner"]
    cxm, czm, s = p["chamfer_x"], p["chamfer_z"], p["inner_slant"]
    top = [np.array([a - 0.002, b]), np.array([-a + cxm, b])]
    inner_top = np.array([-a, b - czm])
    inner_bot = np.array([-a - s, -b])
    upper = np.array(top + [inner_top])
    # inner edge down to the bottom-inner corner (rounded), bottom, outer bottom corner (rounded), outer edge up
    lower = [inner_top + t * (inner_bot + np.array([0, r]) - inner_top) for t in np.linspace(0.15, 1, 4)]
    lower += list(_arc(np.array([-a - s + r, -b + r]), r, 180, 270))
    lower += list(_arc(np.array([a - r, -b + r]), r, 270, 360))
    lower += [np.array([a, b - 0.003]), np.array([a - 0.0005, b - 0.001])]
    pts = np.array(list(upper) + lower)
    return pts, len(upper)


def resample(poly, step=0.0015, closed=False):
    pts = np.vstack([poly, poly[:1]]) if closed else poly
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(int(s[-1] / step), 2)
    q = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(pts.shape[1])], 1)


def model(params, eye_l, eye_r, ear_l=None, ear_r=None):
    """3D polylines of the frames: {"rim_top_{l,r}", "rim_low_{l,r}", "bridge", "bar", "temple_{l,r}"} (temples only
    if ears are given), and the lens outlines {"lens_{l,r}"} (closed)."""
    p = dict(zip(NAMES, params))
    eyes = (eye_l + eye_r) / 2
    out = {}
    pts2, n_up = lens_outline_2d(p)
    tilt, wrap = np.radians(p["tilt"]), np.radians(p["wrap"])
    for side, sx, eye, ear in (("l", -1, eye_l, ear_l), ("r", 1, eye_r, ear_r)):
        centre = np.array([sx * p["cx"], eyes[1] + p["dy"], eye[2] + p["cz"]])
        # lens plane axes: x toward the temple (his left -X), z up; wrapped back at the temple, tilted (bottom in)
        xa = np.array([sx * np.cos(wrap), -np.sin(wrap), 0])
        za = np.array([0, np.sin(tilt), np.cos(tilt)])
        to3 = lambda q: centre + q[:, :1] * xa + q[:, 1:] * za
        lens = to3(pts2)
        out[f"lens_{side}"] = lens
        out[f"rim_top_{side}"] = lens[:n_up]
        out[f"rim_low_{side}"] = np.vstack([lens[n_up - 1:], lens[:1]])
        out[f"_inner_top_{side}"] = lens[n_up - 1]
        a = p["w"] / 2
        out[f"_bar_end_{side}"] = to3(np.array([[-a + p["bar_at"] * p["w"], p["h"] / 2 + p["bar_dz"]]]))[0]
        out[f"_hinge_{side}"] = lens[0]
        if ear is not None:
            hinge = lens[0] + np.array([sx * 0.003, -0.004, 0])
            over = np.array([ear[0] - sx * 0.002, ear[1] + 0.004, ear[2] + 0.012])
            behind = np.array([ear[0] - sx * 0.006, ear[1] - 0.020, ear[2] - 0.012])
            mid = hinge + 0.55 * (over - hinge) + np.array([sx * 0.002, 0, 0])
            out[f"temple_{side}"] = np.array([lens[0], hinge, mid, over, behind])
    bl, br = out["_inner_top_l"], out["_inner_top_r"]
    out["bridge"] = np.array([bl, (bl + br) / 2 + np.array([0, 0.001, 0.0015]), br])
    out["bar"] = np.array([out["_bar_end_l"], out["_bar_end_r"]])
    return out


# ---------------------------------------------------------------- fitting to the photos
EYE_RINGS = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
             [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]]
NOSTRILS = [[79, 166, 59, 75, 60, 20, 238, 239, 241, 125, 19, 94, 2, 97, 98], [309, 392, 289, 305, 290, 250, 458, 459,
                                                                              461, 354, 19, 94, 2, 326, 327]]


def evidence(img, lm2d, seg=None, blur=2.0):
    """Where thin frame metal shows: dark thin lines (black-hat), bright thin lines (top-hat) and green tint, in
    [0, 1]; zero on the eyes and nostrils (dark features the rims never cross) and on
    hair (segmenter); blurred to widen the fit's basin."""
    import cv2
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, k) / 25
    th = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, k) / 35
    green = np.clip((g - r + 6) / 14, 0, 1) * (lum < 210)
    e = np.clip(np.maximum(np.maximum(bh, th), green), 0, 1)
    if seg is not None:
        e *= 1 - seg[..., 2] / 255.0
    block = np.zeros(e.shape, np.uint8)
    for ring in EYE_RINGS + NOSTRILS:  # not the brows: the top rim runs right under them
        cv2.fillPoly(block, [cv2.convexHull(lm2d[ring].astype(np.int32))], 1)
    block = cv2.dilate(block, np.ones((9, 9), np.uint8))
    e[block > 0] = 0
    return cv2.GaussianBlur(e, (0, 0), blur)


def project(cam, X):
    K, R, t = np.asarray(cam["K"]), np.asarray(cam["R"]), np.asarray(cam["t"])
    x = X @ R.T + t
    return x[:, :2] / x[:, 2:3] * K[0, 0] + K[:2, 2], x[:, 2]


def sample(E, uv):
    h, w = E.shape
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    i, j = v.astype(int), u.astype(int)
    fu, fv = u - j, v - i
    return (E[i, j] * (1 - fu) * (1 - fv) + E[i, j + 1] * fu * (1 - fv) + E[i + 1, j] * (1 - fu) * fv
            + E[i + 1, j + 1] * fu * fv)


def fit_points(params, eye_l, eye_r):
    m = model(params, eye_l, eye_r)
    parts = [resample(m[k]) for k in ("rim_top_l", "rim_top_r", "rim_low_l", "rim_low_r", "bridge", "bar")]
    return np.vstack(parts)


SHAPE_LO = np.array([0.026, -0.022, 0.024, 0.044, 0.030, 0.003, 0.001, -0.014, 0.003, 7.99, 4.99, -0.003, 0.15])
SHAPE_HI = np.array([0.046, 0.006, 0.0241, 0.066, 0.056, 0.020, 0.014, 0.014, 0.022, 8.0, 5.0, 0.008, 0.65])
PLACE = {"cx": (0.026, 0.046), "cz": (-0.022, 0.006), "dy": (0.012, 0.038), "tilt": (-5, 25), "wrap": (-5, 15)}


def fit(images, lms, segs, cams, eye_l, eye_r, frontal, seed=0, log=print):
    """Two stages, each a global search (differential evolution) on blurred then sharp evidence, maximising the mean
    evidence under the projected rims:
      A. the frame's shape and placement on the frontal frames only, with depth, tilt and wrap held at typical values
         (24 mm in front of the eyeball centres, 8 deg pantoscopic, 5 deg wrap) - the frontal views see the outline
         undistorted, and one shared shape fitted to all views at once lands in compromises because the head poses
         are a few pixels off at the frames' depth;
      B. with that shape fixed, the placement (cx, cz, dy, tilt, wrap) on all frames.
    Returns (params, {"A": score, "B": score, "per_frame": [...]})."""
    from scipy.optimize import differential_evolution
    ev = {b: [evidence(im, lm, sg, blur=b) for im, lm, sg in zip(images, lms, segs)] for b in (4.0, 1.5)}

    def run(lo, hi, which, blur, x0=None, s=seed):
        E = ev[blur]

        def cost(x):
            P = fit_points(x, eye_l, eye_r)
            return -np.mean([sample(E[i], project(cams[i], P)[0]).mean() for i in which])
        r = differential_evolution(cost, list(zip(lo, hi)), seed=s, popsize=20, maxiter=200, tol=1e-7, polish=True,
                                   x0=x0)
        return r.x, -r.fun
    xa, _ = run(SHAPE_LO, SHAPE_HI, frontal, 4.0)
    xa, sa = run(SHAPE_LO, SHAPE_HI, frontal, 1.5, xa, seed + 1)
    lo, hi = xa - 1e-9, xa + 1e-9
    for n, (a, b) in PLACE.items():
        k = NAMES.index(n)
        lo[k], hi[k] = a, b
    allf = list(range(len(cams)))
    xb, _ = run(lo, hi, allf, 4.0, np.clip(xa, lo, hi))
    xb, sb = run(lo, hi, allf, 1.5, xb, seed + 1)
    P = fit_points(xb, eye_l, eye_r)
    per = [float(sample(ev[1.5][i], project(cams[i], P)[0]).mean()) for i in allf]
    log(f"  glasses: frontal shape score {sa:.3f}, all-frame placement score {sb:.3f}")
    return xb, {"A": float(sa), "B": float(sb), "per_frame": per}


def rim_mask(params, eye_l, eye_r, ear_l, ear_r, cam, size, px=5, px_low=None):
    """Image mask of the frames (rims, bars, temples) drawn `px` pixels thick (the thin lower rims `px_low`), for
    inpainting."""
    import cv2
    w, h = size
    m = np.zeros((h, w), np.uint8)
    mdl = model(params, eye_l, eye_r, ear_l, ear_r)
    for k, poly in mdl.items():
        if k.startswith("_") or k.startswith("lens"):
            continue
        uv, z = project(cam, resample(poly, 0.001))
        thick = px_low if (px_low and k.startswith("rim_low")) else px
        cv2.polylines(m, [np.round(uv).astype(np.int32)], False, 1, thick, lineType=cv2.LINE_8)
    return m.astype(bool)


def lens_masks(params, eye_l, eye_r, cam, size):
    """Image masks of the two lens openings."""
    import cv2
    w, h = size
    mdl = model(params, eye_l, eye_r)
    out = []
    for side in ("l", "r"):
        m = np.zeros((h, w), np.uint8)
        uv, _ = project(cam, resample(mdl[f"lens_{side}"], 0.001, closed=True))
        cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out


# ---------------------------------------------------------------- mesh
def tube(points, radius, closed=False, sides=8):
    pts = np.asarray(points, float)
    n = len(pts)
    verts, faces = [], []
    for i, p in enumerate(pts):
        a = pts[(i - 1) % n] if closed or i > 0 else p
        b = pts[(i + 1) % n] if closed or i < n - 1 else p
        t = unit(b - a)
        ref = np.array([0, 0, 1.0]) if abs(t[2]) < 0.9 else np.array([0, 1.0, 0])
        s = unit(np.cross(t, ref))
        u = np.cross(s, t)
        for k in range(sides):
            ang = 2 * np.pi * k / sides
            verts.append(p + radius * (np.cos(ang) * s + np.sin(ang) * u))
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        for k in range(sides):
            k2 = (k + 1) % sides
            faces += [(i * sides + k, j * sides + k, j * sides + k2), (i * sides + k, j * sides + k2, i * sides + k2)]
    return np.array(verts), np.array(faces)


def mesh(params, eye_l, eye_r, ear_l, ear_r):
    """{"frame_green", "frame_grey", "lens"}: (verts, tris) in the avatar rest frame."""
    mdl = model(params, eye_l, eye_r, ear_l, ear_r)
    out = {}
    groups = {"frame_green": [("rim_top_l", RIM_TOP), ("rim_top_r", RIM_TOP), ("bridge", RIM_TOP), ("bar", RIM_LOW),
                              ("temple_l", TEMPLE_R), ("temple_r", TEMPLE_R)],
              "frame_grey": [("rim_low_l", RIM_LOW), ("rim_low_r", RIM_LOW)]}
    for g, items in groups.items():
        V, F = [], []
        for key, r in items:
            pts = resample(mdl[key], 0.0015) if key.startswith("rim") else (
                resample(mdl[key], 0.003) if key.startswith("temple") else resample(mdl[key], 0.002))
            v, f = tube(pts, r)
            F.append(f + sum(len(x) for x in V))
            V.append(v)
        out[g] = (np.vstack(V), np.vstack(F))
    V, F = [], []
    for side in ("l", "r"):  # flat lens fans, 0.4 mm behind the rim line
        lens = resample(mdl[f"lens_{side}"], 0.002, closed=True)
        c = lens.mean(0)
        n = unit(np.cross(lens[len(lens) // 4] - c, lens[0] - c))
        lens = lens - 0.0004 * np.sign(n[1]) * n
        base = sum(len(x) for x in V)
        V.append(np.vstack([c - 0.0004 * np.sign(n[1]) * n, lens]))
        F.append(np.array([(base, base + 1 + i, base + 1 + (i + 1) % len(lens)) for i in range(len(lens))]))
    out["lens"] = (np.vstack(V), np.vstack(F))
    return out
