"""Krishna's hair for the head fit: a sculpted shell over the fitted scalp plus tufts of hair cards, one RGBA atlas.

Shell: a height field over directions from a point inside the head. Where hair grows is voted from the photos
(scalp points that project onto the segmenter's hair vs face skin), defaulting to "hair above the ears and down to
the nape" where no frame sees the scalp. How thick it is comes from the visual hull of the person's silhouettes in
all the solved frames (the largest radius along each direction that stays inside every silhouette), capped by a
prior (tall voluminous front-top up to ~6 cm, short sides ~1.5 cm, short back ~2 cm) because ten frames between -35 and +20
degrees of yaw do not close the hull at the back. The shell's colour is projected from the frames (hair pixels
only), unseen parts filled, then modulated by strand noise. Cards: short curved strips rooted in the shell over the
top and sides, along a backward flow, with a procedural strand texture, to break up the shell's silhouette.

Coordinates: avatar rest frame (metres, Z-up, facing +Y). Atlas: u in [0, 0.5) shell (theta, phi), [0.5, 1] cards.
"""
import numpy as np

N_THETA, N_PHI = 72, 144
THETA_MAX = np.radians(118)  # from straight up to a little below horizontal (the nape)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def directions(n_theta=N_THETA, n_phi=N_PHI):
    """Unit directions on a (theta from +Z, phi from +Y toward -X... i.e. his left) grid, shape (nt, np, 3)."""
    th = np.linspace(0, THETA_MAX, n_theta)
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.stack([-np.sin(T) * np.sin(P), np.sin(T) * np.cos(P), np.cos(T)], -1), T, P


def thickness_cap(d):
    """Prior maximum hair thickness (m) by direction: voluminous on top and toward the front, short at the sides and
    back."""
    up, fwd, side = d[..., 2], d[..., 1], np.abs(d[..., 0])
    top = smoothstep(0.35, 0.85, up)
    # the hair rises off the scalp; along directions that point forward (over the forehead) a radial thickness would
    # overhang the face like a visor, so the cap shrinks there; toward the crown and back it shrinks too (his hair is
    # tallest over the front of the head; no frame sees the top-back, where the hull alone would leave a tall wedge)
    return (0.014 + 0.055 * top * (1 - 0.75 * smoothstep(0.2, 0.6, fwd)) * (1 - 0.6 * smoothstep(-0.05, 0.5, -fwd))
            - 0.004 * smoothstep(0.6, 0.9, side) - 0.004 * smoothstep(0.2, 0.6, fwd))


def scalp_radius(c, d, V, T, raycast):
    """Distance from c to the head surface along each direction (inf where no hit)."""
    flat = d.reshape(-1, 3)
    tri, _, dist = raycast(np.repeat(c[None], len(flat), 0), flat, V, T)
    return np.where(tri >= 0, dist, np.inf).reshape(d.shape[:2])


def project(cam, X):
    K, R, t = np.asarray(cam["K"]), np.asarray(cam["R"]), np.asarray(cam["t"])
    x = X @ R.T + t
    return x[..., :2] / x[..., 2:3] * K[0, 0] + K[:2, 2], x[..., 2], -R.T @ t


def sample_mask(mask, uv):
    h, w = mask.shape
    j = np.round(uv[..., 0]).astype(int)
    i = np.round(uv[..., 1]).astype(int)
    inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    out = np.full(uv.shape[:-1], np.nan)
    out[inside] = mask[i[inside], j[inside]]
    return out


def hair_region(c, d, rs, cams, hair_masks, face_masks, normals):
    """Per direction: 1 = hair grows on the scalp there, 0 = bare skin, voted over the frames that see the scalp
    point squarely; unseen directions take the prior (hair above the ear tops and at the back above the nape)."""
    P = c + rs[..., None] * d
    vote, wsum = np.zeros(d.shape[:2]), np.zeros(d.shape[:2])
    for cam, hm, fm in zip(cams, hair_masks, face_masks):
        uv, z, C = project(cam, P + 0.004 * d)
        view = C - P
        view /= np.linalg.norm(view, axis=-1, keepdims=True)
        cos = (normals * view).sum(-1)
        h, f = sample_mask(hm, uv), sample_mask(fm, uv)
        ok = np.isfinite(h) & (cos > 0.3) & ((h > 0.5) | (f > 0.5))
        vote[ok] += (cos * (h > f))[ok]
        wsum[ok] += cos[ok]
    prior = np.maximum(smoothstep(1.715, 1.74, P[..., 2]),
                       smoothstep(0.02, -0.01, P[..., 1]) * smoothstep(1.64, 1.67, P[..., 2]))
    seen = smoothstep(0.2, 1.0, wsum)
    return np.where(wsum > 0, vote / np.maximum(wsum, 1e-9), 0) * seen + prior * (1 - seen)


def visual_hull_radius(c, d, rs, cams, person_masks, r_max=0.14, step=0.002, tolerate=2):
    """Largest radius along each direction (from the scalp out to rs + r_max) whose point projects inside the
    person's silhouette in all frames but at most `tolerate` of them (points outside a frame's image do not cut).
    A strict hull (tolerate=0) is carved to the bare skull at the temples by the one or two frames whose solved
    head pose is a few pixels off there, though his hair visibly stands out from the sides in the frontal frames."""
    out = rs.copy()
    alive = np.isfinite(rs)
    for k in range(1, int(r_max / step) + 1):
        r = rs + k * step
        P = c + r[..., None] * d
        outside = np.zeros(d.shape[:2], int)
        for cam, pm in zip(cams, person_masks):
            uv, _, _ = project(cam, P)
            v = sample_mask(pm, uv)
            outside += np.isfinite(v) & (v < 0.5)
        alive &= outside <= tolerate
        out = np.where(alive, r, out)
    return out


def blur_sphere(a, sigma_cells=2.0):
    """Gaussian blur on the (theta, phi) grid, phi wrapping."""
    import cv2
    pad = int(3 * sigma_cells) + 1
    b = np.concatenate([a[:, -pad:], a, a[:, :pad]], 1).astype(np.float32)
    b = cv2.GaussianBlur(b, (0, 0), sigma_cells, borderType=cv2.BORDER_REFLECT)
    return b[:, pad:-pad]


def shell_mesh(c, d, rs, h, region, T, P, lift=0.0015):
    """Quads over grid cells whose corners all have hair (region > 0.35); vertices at the scalp + lift + thickness;
    UVs (shell half of the atlas): u = phi / 2pi / 2, v = 1 - theta / THETA_MAX."""
    nt, nph = d.shape[:2]
    r = rs + lift + h
    V = (c + r[..., None] * d).reshape(-1, 3)
    uv = np.stack([P / (2 * np.pi) * 0.5, 1 - T / THETA_MAX], -1).reshape(-1, 2)
    idx = np.arange(nt * nph).reshape(nt, nph)
    good = (region > 0.35) & np.isfinite(rs)
    tris, tuv = [], []
    for i in range(nt - 1):
        for j in range(nph):
            j2 = (j + 1) % nph
            q = [idx[i, j], idx[i + 1, j], idx[i + 1, j2], idx[i, j2]]
            if not all(good.reshape(-1)[k] for k in q):
                continue
            quv = uv[q].copy()
            if j2 == 0:  # the seam: the wrapped column's u is 0.5, not 0
                quv[2, 0] = quv[3, 0] = 0.5
            for a, b, cc in ((0, 1, 2), (0, 2, 3)):
                tris.append((q[a], q[b], q[cc]))
                tuv.append(quv[[a, b, cc]])
    tris = np.array(tris)
    # outward-facing: the winding must give normals away from c
    n = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    if (n * (V[tris].mean(1) - c)).sum(1).mean() < 0:
        tris, tuv = tris[:, ::-1], [t[::-1] for t in tuv]
    used = np.unique(tris)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    return V[used], remap[tris], np.array(tuv)


def strand_texture(size, colour, rng, n=900):
    """RGBA strand card texture (rows top-down): thin wavy vertical strands, alpha tapering toward the tip (top)."""
    import cv2
    h, w = size
    img = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    ys = np.arange(h)
    for _ in range(n):
        x0 = rng.uniform(0, w)
        amp, freq, ph = rng.uniform(2, 10), rng.uniform(1.5, 4) * 2 * np.pi / h, rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.55, 1.0) * h
        top = h - length
        xs = x0 + amp * np.sin(freq * ys + ph)
        shade = rng.uniform(0.5, 1.15)
        for y in range(int(top), h, 2):
            x = int(xs[y]) % w
            a = smoothstep(top, top + 0.35 * length, y)
            cv2.line(img, (x, y), (int(xs[min(y + 2, h - 1)]) % w, min(y + 2, h - 1)), tuple(float(v) for v in colour * shade), 1)
            alpha[y:y + 2, x] = np.maximum(alpha[y:y + 2, x], a)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    img = cv2.GaussianBlur(img, (0, 0), 0.5)
    return np.concatenate([np.clip(img, 0, 1), np.clip(alpha * 1.6, 0, 1)[..., None]], -1)


def cards(c, d, rs, h, region, rng, n=160):
    """A few hair cards: curved strips (3 segments, 0.8-1.4 cm wide, 2.5-4.5 cm long) rooted just inside the shell on
    the thick top, lying almost flat along a backward flow, a little wave: they soften the shell's surface without
    spiking its silhouette (at ride distance the silhouette is what reads). UVs in the cards half of the atlas."""
    nt, nph = d.shape[:2]
    weight = (region > 0.6) * (h > 0.015) * np.isfinite(rs)  # only where the hair is thick (top and front)
    pick = rng.choice(nt * nph, size=n, p=(weight / weight.sum()).ravel())
    i, j = np.unravel_index(pick, (nt, nph))
    verts, tris, uvs = [], [], []
    flow_hint = np.array([0, -1.0, -0.35])
    for k, (a, b) in enumerate(zip(i, j)):
        n_out = d[a, b]
        root = c + (rs[a, b] + h[a, b] * rng.uniform(0.7, 0.95)) * n_out
        t = flow_hint - (flow_hint @ n_out) * n_out
        t = t / max(np.linalg.norm(t), 1e-6)
        t = t + 0.35 * rng.normal(size=3)
        t = t - (t @ n_out) * n_out
        t /= np.linalg.norm(t)
        side = np.cross(n_out, t)
        L = rng.uniform(0.025, 0.045) * (0.6 + 0.4 * smoothstep(0.003, 0.03, h[a, b]))
        wdt = rng.uniform(0.008, 0.014)
        lean = rng.uniform(0.02, 0.12) * min(1.0, h[a, b] / 0.02)  # nearly lying on the shell: no spikes
        pts = [root + L * s * t + L * lean * s * (1 - 0.6 * s) * n_out + 0.004 * np.sin(6 * s + k) * side
               for s in (0, 1 / 3, 2 / 3, 1)]
        base = len(verts)
        u0 = 0.5 + 0.5 * rng.uniform(0, 0.75)
        for s_i, p in enumerate(pts):
            wv = wdt * (1 - 0.35 * s_i / 3)
            verts += [p - 0.5 * wv * side, p + 0.5 * wv * side]
            v = s_i / 3
            uvs_row = [(u0, v), (u0 + 0.5 * 0.25, v)]
            uvs.append(uvs_row)
        for s_i in range(3):
            q = [base + 2 * s_i, base + 2 * s_i + 1, base + 2 * s_i + 3, base + 2 * s_i + 2]
            tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    verts = np.array(verts)
    uv_v = np.array(uvs).reshape(-1, 2)
    tris = np.array(tris)
    return verts, tris, uv_v[tris]


def grid_sample(a, T, P):
    """Bilinear sample of a (theta, phi) grid array at angles T, P (phi wraps)."""
    nt, nph = a.shape[:2]
    ti = np.clip(T / THETA_MAX * (nt - 1), 0, nt - 1.001)
    pj = (P / (2 * np.pi) * nph) % nph
    i, j = ti.astype(int), pj.astype(int)
    fi, fj = ti - i, pj - j
    j2 = (j + 1) % nph
    if a.ndim == 3:
        fi, fj = fi[..., None], fj[..., None]
    return (a[i, j] * (1 - fi) * (1 - fj) + a[i + 1, j] * fi * (1 - fj) + a[i, j2] * (1 - fi) * fj
            + a[i + 1, j2] * fi * fj)


def shell_texture(c, rs, h, region, cams, images_lin, hair_masks, exposure, gains, size=1024, rng=None, log=print):
    """Shell half of the atlas (size x size RGBA, rows top-down = v from 1 to 0): hair colour projected from the
    frames (hair pixels only, cos^2-weighted, same exposure and per-frame gains as the skin), push-pull filled where
    unseen, modulated by streaks along the flow, alpha from the hair region (noisy at the hairline)."""
    import cv2
    from head_texture import push_pull, linear_to_srgb
    v = 1 - (np.arange(size) + 0.5) / size
    u = (np.arange(size) + 0.5) / size
    T = (1 - v)[:, None] * THETA_MAX * np.ones((1, size))
    P = u[None, :] * 2 * np.pi * np.ones((size, 1))
    d = np.stack([-np.sin(T) * np.sin(P), np.sin(T) * np.cos(P), np.cos(T)], -1)
    rr = grid_sample(np.where(np.isfinite(rs), rs, 0.1) + 0.0015 + h, T, P)
    X = c + rr[..., None] * d
    reg = grid_sample(region, T, P)
    col, wsum = np.zeros((size, size, 3)), np.zeros((size, size))
    for cam, img, hm, g in zip(cams, images_lin, hair_masks, gains):
        uv, z, C = project(cam, X)
        view = C - X
        view /= np.linalg.norm(view, axis=-1, keepdims=True)
        cos = (d * view).sum(-1)
        hmv = sample_mask(hm, uv)
        ok = np.isfinite(hmv) & (hmv > 0.6) & (cos > 0.15)
        j = np.clip(np.round(uv[..., 0]).astype(int), 0, img.shape[1] - 1)
        i = np.clip(np.round(uv[..., 1]).astype(int), 0, img.shape[0] - 1)
        w = np.where(ok, cos ** 2, 0)
        col += img[i, j] * g * w[..., None]
        wsum += w
    seen = wsum > 0.05
    col = np.where(seen[..., None], col / np.maximum(wsum, 1e-9)[..., None], 0) * exposure
    # the photos' glossy highlights on the hair would bake in as pale patches: luminance capped at 1.5x the median
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    cap = 1.5 * np.median(lum[seen])
    col *= np.where(lum > cap, cap / np.maximum(lum, 1e-9), 1)[..., None]
    log(f"  hair shell texels seen in the photos: {seen[reg > 0.35].mean():.0%}")
    filled = push_pull(col.astype(np.float32), np.clip(wsum / 0.3, 0, 1).astype(np.float32))
    rng = rng or np.random.default_rng(5)
    noise = rng.random((size, size)).astype(np.float32)
    streak = cv2.GaussianBlur(noise, (0, 0), sigmaX=0.8, sigmaY=14)  # along v (theta): front-to-back strands
    streak = (streak - streak.mean()) / (streak.std() + 1e-6)
    # his waves: soft light/dark bands across the flow (every ~2 cm front to back, meandering sideways), in the
    # texture rather than the silhouette
    vv, uu = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
    wave = np.sin(2 * np.pi * (11 * vv + 0.35 * np.sin(2 * np.pi * 9 * uu) + 0.15 * np.sin(2 * np.pi * 23 * uu)))
    rgb = filled * np.clip(1 + 0.22 * streak + 0.28 * wave, 0.4, 1.8)[..., None]
    edge = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.5)
    alpha = (reg + 0.5 * (edge - 0.5) > 0.5).astype(np.float32)
    return np.concatenate([linear_to_srgb(rgb), alpha[..., None]], -1)


HEAD_POINT = np.array([0, 0.03, 1.72])  # rays start here (inside the cranium, ~ear height, behind the ears' front)


def build(V, T, cams, segs, images_lin, tex_idx, exposure, gains, raycast, seed=3, log=print):
    """The hair: (verts, tris, per-corner uvs) of shell + cards, the RGBA atlas (1024 x 2048, rows top-down), stats
    and the envelope grid (c, rs, h, region). V, T: the fitted head; cams/segs/images_lin: all solved frames (segs: the segmenter images scaled to [0, 1],
    channels body-skin, face-skin, hair); tex_idx: the frames whose colours go on the shell, with their per-frame
    gains; exposure: the skin texture's exposure factor (same brightness scale)."""
    from head_texture import linear_to_srgb, srgb_to_linear
    c = HEAD_POINT
    d, TH, PH = directions()
    rs = scalp_radius(c, d, V, T, raycast)
    hair_m, face_m = [s[..., 2] for s in segs], [s[..., 1] for s in segs]
    person = [np.clip(s.sum(-1), 0, 1) for s in segs]
    X = c + np.where(np.isfinite(rs), rs, 0.1)[..., None] * d
    nrm = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
    nrm *= np.sign((nrm * d).sum(-1, keepdims=True))
    region = blur_sphere(hair_region(c, d, rs, cams, hair_m, face_m, nrm), 1.5)
    rvh = visual_hull_radius(c, d, rs, cams, person)
    h_hull = np.where(np.isfinite(rs), rvh - np.where(np.isfinite(rs), rs, 0), 0)
    cap = thickness_cap(d)
    h = np.minimum(np.clip(h_hull, 0.004, None), cap)
    h = blur_sphere(h, 4.0) * smoothstep(0.3, 0.95, blur_sphere(region, 5.0))
    hair = region > 0.5
    stats = {"thickness_max_mm": float(h.max() * 1000), "thickness_top_median_mm": float(np.median(h[d[..., 2] > 0.85]) * 1000),
             "thickness_back_median_mm": float(np.median(h[(d[..., 1] < -0.7) & hair]) * 1000),
             "thickness_side_median_mm": float(np.median(h[(np.abs(d[..., 0]) > 0.8) & hair]) * 1000),
             "hull_limited_fraction": float(np.mean((h_hull < cap)[hair])), "hair_top_z": float((c + (rs + h)[..., None] * d)[..., 2][hair & np.isfinite(rs)].max())}
    log(f"  hair: {stats}")
    sv, st, suv = shell_mesh(c, d, rs, h, region, TH, PH)
    rng = np.random.default_rng(seed)
    shell = shell_texture(c, rs, h, region, [cams[i] for i in tex_idx], [images_lin[i] for i in tex_idx],
                          [hair_m[i] for i in tex_idx], exposure, gains, rng=rng, log=log)
    colour = np.median(srgb_to_linear(shell[..., :3][shell[..., 3] > 0.5]), 0)
    stats["colour_srgb"] = linear_to_srgb(colour).tolist()
    strands = strand_texture((1024, 1024), linear_to_srgb(colour), rng)
    cv_, ct, cuv = cards(c, d, rs, h, region, rng)
    verts = np.vstack([sv, cv_])
    tris = np.vstack([st, ct + len(sv)])
    uvs = np.vstack([suv, cuv])
    grid = {"c": c, "rs": rs, "h": h, "region": region, "hull": blur_sphere(h_hull, 2.0)}  # head_apply.stock_hair
    return verts, tris, uvs, np.concatenate([shell, strands], 1), stats, grid
