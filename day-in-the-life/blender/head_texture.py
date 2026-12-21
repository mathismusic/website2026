"""The head's skin albedo from the selfie frames, in the base mesh's UV layout (head_fit's texture step).

Per texel of the head's UV island: its point and normal on the fitted head; per chosen frame (glasses inpainted
away first): the pixel it projects to, whether it is visible there (z-buffer of the fitted head + eyes), and a
weight cos(view angle)^4 (frontal frames win the front of the face, the three-quarter frames the cheeks, ears and
temples). Frames are gain-matched to the frontal one on the texels they share, blended in linear light, and texels
no frame saw (behind the ears, the back of the neck and scalp) are filled by push-pull diffusion from the seen ones
(so hair colour spreads over the scalp and skin colour round the neck), plus a little of avatar_prep's skin detail.
"""
import numpy as np

SIZE = 2048


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def uv_islands(uvs):
    """Island label per triangle: triangles sharing a UV corner position are joined (union-find)."""
    key = np.round(uvs.reshape(-1, 2) * 1e5).astype(np.int64)
    _, corner_id = np.unique(key[:, 0] * 10 ** 7 + key[:, 1], return_inverse=True)
    corner_id = corner_id.reshape(-1, 3)
    parent = np.arange(corner_id.max() + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in corner_id:
        for p, q in ((a, b), (b, c)):
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rp] = rq
    return np.array([find(t[0]) for t in corner_id])


def raster_uv(uvs, size=SIZE):
    """Per texel (rows from v = 0 up, like Blender's pixels): triangle index (-1 = none) and barycentrics (b1, b2)."""
    tri = -np.ones((size, size), np.int32)
    bary = np.zeros((size, size, 2), np.float32)
    for k, t in enumerate(uvs * size - 0.5):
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
        inside = (l1 > -0.02) & (l2 > -0.02) & (l3 > -0.02)
        tri[ys[inside], xs[inside]] = k
        bary[ys[inside], xs[inside]] = np.stack([l2[inside], l3[inside]], -1)  # weights of corners 1 and 2
    return tri, bary


def zbuffer(V, T, cam, size, scale=0.5):
    """Depth map (camera z, metres) of triangles T over V seen by cam, at `scale` of the image size."""
    K, R, t = np.asarray(cam["K"]), np.asarray(cam["R"]), np.asarray(cam["t"])
    w, h = int(size[0] * scale), int(size[1] * scale)
    x = V @ R.T + t
    uv = (x[:, :2] / x[:, 2:3] * K[0, 0] + K[:2, 2]) * scale - 0.5
    z = np.full((h, w), np.inf)
    for tri in T:
        p, d = uv[tri], x[tri, 2]
        lo, hi = np.floor(p.min(0)).astype(int), np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], w - 1), min(hi[1], h - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        (ax, ay), (bx, by), (cx, cy) = p
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / det
        l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / det
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-3) & (l2 >= -1e-3) & (l3 >= -1e-3)
        dz = l1 * d[0] + l2 * d[1] + l3 * d[2]
        sub = z[ys[inside], xs[inside]]
        z[ys[inside], xs[inside]] = np.minimum(sub, dz[inside])
    return z


def bilinear(img, uv):
    """img (h, w, c) sampled at pixel coordinates uv (n, 2), clamped at the borders."""
    h, w = img.shape[:2]
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    i, j = v.astype(int), u.astype(int)
    fu, fv = (u - j)[:, None], (v - i)[:, None]
    return (img[i, j] * (1 - fu) * (1 - fv) + img[i, j + 1] * fu * (1 - fv) + img[i + 1, j] * (1 - fu) * fv
            + img[i + 1, j + 1] * fu * fv)


def push_pull(img, weight, levels=10):
    """Fill low-weight texels smoothly: a weighted image pyramid (each level halves the size, averaging by weight),
    then from the coarsest level up, each level is blended over a bilinear upsampling of the coarser one by its
    weight."""
    import cv2
    pyr = [(img * weight[..., None], weight)]
    for _ in range(levels):
        num, den = pyr[-1]
        if min(den.shape) < 2:
            break
        h, w = den.shape[0] // 2, den.shape[1] // 2
        pyr.append((cv2.resize(num, (w, h), interpolation=cv2.INTER_AREA),
                    cv2.resize(den, (w, h), interpolation=cv2.INTER_AREA)))
    num, den = pyr[-1]
    mean = pyr[0][0].reshape(-1, img.shape[-1]).sum(0) / max(float(pyr[0][1].sum()), 1e-6)
    out = np.where(den[..., None] > 1e-6, num / np.maximum(den, 1e-6)[..., None], mean)  # empty coarse texels: mean
    for num, den in reversed(pyr[:-1]):
        up = cv2.resize(out, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(den * 4, 0, 1)[..., None]  # a level's own value wherever it has a quarter of a texel's weight
        out = np.where(den[..., None] > 1e-6, num / np.maximum(den, 1e-6)[..., None], 0) * a + up * (1 - a)
    return out


def sh_basis(n):
    """Real spherical harmonics up to order 2 (unnormalised: 1, y, z, x, xy, yz, 3z^2-1, xz, x^2-y^2) of unit
    normals n (m, 3)."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def box_blur(img, r):
    import cv2
    return cv2.blur(img, (2 * r + 1, 2 * r + 1))


def glasses_mask(img, lm2d, seg, glasses_params, eye_l, eye_r, ear_l, ear_r, cam):
    """Pixels of the spectacle frames: near the fitted 3D frame's projection (within ~10 px), where the thin-metal
    evidence is high, plus the projected frame itself drawn 9 px wide (the fitted frame is a few px off in places);
    grown by 2 px."""
    import cv2
    import head_glasses as hg
    size = (img.shape[1], img.shape[0])
    model = hg.rim_mask(glasses_params, eye_l, eye_r, ear_l, ear_r, cam, size, px=9, px_low=15).astype(np.uint8)
    near = cv2.dilate(model, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    ev = hg.evidence(img, lm2d, seg, blur=0.7)
    m = (model > 0) | (near & (ev > 0.25))
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


def build(V, T_all, uvs_all, head_tri_ids, nose_tri, eyes_part, cams, frames, roles, glasses, base_skin, seg_dir,
          frames_dir, lms, scalp, skin_target, probe_centres, size=SIZE, log=print, debug=None):
    """The head texture (size, size, 4) RGBA in [0, 1], rows from v = 0 up, sRGB colour; alpha = the head island.
    V: fitted base vertices; T_all, uvs_all: body triangles and their per-corner UVs; head_tri_ids: triangles of the
    head and neck (for visibility); nose_tri: a triangle of the face (picks the head's UV island); eyes_part: the
    fitted Eyes proxy (occludes the eye sockets); cams/frames/roles/lms: the solved frames to project;
    glasses: (params, eye_l, eye_r, ear_l, ear_r); base_skin: avatar_prep's skin texture (rows from v = 0 up);
    scalp(P) -> [0, 1]: how surely a point is under the hair (unseen texels there are filled with the hair colour);
    skin_target: avatar_prep's sRGB skin colour, whose luminance the photo skin is scaled to (the photos' exposure is
    arbitrary; the body keeps avatar_prep's tone, so the face must sit at the same brightness); probe_centres:
    {"cheek": [points], "chin": [points]} on the fitted face (texels within 1 cm are the cheek and chin probes)."""
    import cv2
    isl = uv_islands(uvs_all)
    head_island = isl == isl[nose_tri]
    # plus the neck above the collar, which lies in avatar_prep's torso island: the photos see it (open collar), and
    # painting it too carries the photo skin across the jaw seam down to the collar, where it fades into the body
    cent = V[T_all].mean(1)
    neck = ~head_island & (cent[:, 2] > 1.48) & (np.abs(cent[:, 0]) < 0.08) & (cent[:, 1] > -0.12)
    island = np.flatnonzero(head_island | neck)
    log(f"  head UV island: {head_island.sum()} triangles, + {neck.sum()} neck triangles of the torso island")
    tri_map, bary = raster_uv(uvs_all[island], size)
    has = tri_map >= 0
    T = T_all[island][tri_map[has]]
    on_neck = neck[island][tri_map[has]]
    b = bary[has]
    P = V[T[:, 0]] + b[:, :1] * (V[T[:, 1]] - V[T[:, 0]]) + b[:, 1:] * (V[T[:, 2]] - V[T[:, 0]])
    fn = np.cross(V[T_all[:, 1]] - V[T_all[:, 0]], V[T_all[:, 2]] - V[T_all[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, T_all[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    N = vn[T[:, 0]] * (1 - b.sum(1, keepdims=True)) + vn[T[:, 1]] * b[:, :1] + vn[T[:, 2]] * b[:, 1:]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    # the de-lighting below uses normals smoothed over ~1 cm (neighbour averaging), so it follows the head's shapes
    # (the under-jaw faces down) but not the fitted mesh's small errors round the eyelids, nostrils and lips
    sn = vn.copy()
    for _ in range(8):
        acc = np.zeros_like(sn)
        for a_, b_ in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
            np.add.at(acc, T_all[:, a_], sn[T_all[:, b_]])
        sn = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    NS = sn[T[:, 0]] * (1 - b.sum(1, keepdims=True)) + sn[T[:, 1]] * b[:, :1] + sn[T[:, 2]] * b[:, 1:]
    NS /= np.maximum(np.linalg.norm(NS, axis=1, keepdims=True), 1e-12)
    occ_V = np.vstack([V, eyes_part["verts"]])
    occ_T = np.vstack([T_all[head_tri_ids], eyes_part["tris"] + len(V)])
    role_w = {"front": 1.0, "left34": 0.9, "right34": 0.9, "down": 0.5}
    # zones on the head (avatar frame): the stubble (lower face, jaw, under the chin), the eyes and brows (their dark
    # albedo would read as shadow), the cheek and chin probes
    stubble = (P[:, 2] > 1.565) & (P[:, 2] < 1.668) & (P[:, 1] > 0.02)
    features = (P[:, 2] > 1.695) & (P[:, 2] < 1.745) & (P[:, 1] > 0.09) & (np.abs(P[:, 0]) < 0.065)
    clean = ~stubble & ~features & (P[:, 2] < 1.80)
    near = lambda centres: np.min([np.linalg.norm(P - c_, axis=1) for c_ in centres], 0) < 0.01
    cheek_zone = near(probe_centres["cheek"]) & (N[:, 1] > 0.3)
    chin_zone = near(probe_centres["chin"]) & (N[:, 1] > 0.3)
    cols, wts, used, normals_cam, fit_masks = [], [], [], [], []
    for cam, fr, role, lm in zip(cams, frames, roles, lms):
        img = cv2.imread(str(frames_dir / f"f{fr:03d}.jpg"))
        seg = cv2.imread(str(seg_dir / f"f{fr:03d}.png"))
        gm = glasses_mask(img, lm, seg, *glasses, cam)
        img = cv2.inpaint(img, gm.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        if debug is not None:
            debug[f"inpainted_{fr}"] = (img, gm)
        lin = srgb_to_linear(img[..., ::-1].astype(np.float32) / 255)
        K, R, t = np.asarray(cam["K"]), np.asarray(cam["R"]), np.asarray(cam["t"])
        x = P @ R.T + t
        uv = x[:, :2] / x[:, 2:3] * K[0, 0] + K[:2, 2]
        C = -R.T @ t
        view = C - P
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = (N * view).sum(1)
        zb = zbuffer(occ_V, occ_T, cam, (img.shape[1], img.shape[0]), 0.5)
        zi = np.clip((uv * 0.5 - 0.5).round().astype(int), 0, [zb.shape[1] - 1, zb.shape[0] - 1])
        vis = x[:, 2] <= zb[zi[:, 1], zi[:, 0]] + 0.004
        inside = (uv[:, 0] > 1) & (uv[:, 0] < img.shape[1] - 2) & (uv[:, 1] > 1) & (uv[:, 1] < img.shape[0] - 2)
        person = (seg.astype(np.float32).sum(-1) / 255 > 0.5)  # hair + face skin + body skin
        skin_px = (seg[..., 0].astype(np.float32) + seg[..., 1]) / 255 > 0.6  # skin only, kept 10 px off its
        # edges (the segmenter works at 256 px): the neck must not take the shirt's collar, its pale fabric or its
        # dark stripes (which the segmenter can call hair)
        skin_px = cv2.erode(skin_px.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        col = bilinear(lin, uv)
        on_person = bilinear(person.astype(np.float32)[..., None], uv)[:, 0] > 0.5
        on_skin = bilinear(skin_px.astype(np.float32)[..., None], uv)[:, 0] > 0.5
        on_person = np.where(on_neck, on_skin, on_person)
        w = np.where(vis & inside & on_person & (cos > 0.2), np.clip(cos, 0, 1) ** 4, 0) * role_w[role]
        normals_cam.append(NS @ R.T)  # for the de-lighting below
        fit_masks.append((w > 0.05) & on_skin & clean)
        cols.append(col), wts.append(w), used.append(fr)
        log(f"  frame {fr:3d} ({role}): {np.count_nonzero(gm)} glasses px inpainted, "
            f"{np.count_nonzero(w > 0.05)} texels seen")
    cols, wts = np.array(cols), np.array(wts)
    # de-light: the room's illumination as 2nd-order spherical harmonics of the camera-frame normal (he holds the
    # phone in front of him under fixed office lights, so the light is fixed relative to the camera), one fit for
    # all frames (the head's turns spread the normals; fitted per frame, the three-quarter views were degenerate:
    # negative constant terms), least squares over clean skin (segmenter skin, not the stubble zone, eyes, brows or
    # lips; each frame first scaled to its median there), the 2nd-order band lightly damped. It is fitted to the
    # luminance and divided out of all three channels alike (fitted per channel, the extrapolation to the under-jaw
    # tinted the stubble grey-green and the neck magenta: the shirt's green bounce); the shading is normalised to 1
    # on the cheeks and limited to [0.4, 2.5] (the chin front, at ~0.45 of the cheeks, is fully corrected)
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    A, b = [], []
    for col, Nc, m in zip(cols, normals_cam, fit_masks):
        A.append(sh_basis(Nc[m]))
        lum_m = col[m] @ lum_w
        b.append(lum_m / np.median(lum_m))
    A, b = np.vstack(A), np.concatenate(b)
    damp = 0.3 * np.sqrt(len(A)) * np.eye(9)[4:]
    coef = np.linalg.lstsq(np.vstack([A, damp]), np.r_[b, np.zeros(5)], rcond=None)[0]
    cols_raw = cols.copy()
    shade_chin = []
    for k, Nc in enumerate(normals_cam):
        shade = sh_basis(Nc) @ coef
        ref = cheek_zone & (wts[k] > 0.05)
        shade /= np.median(shade[ref]) if ref.sum() > 100 else np.median(shade[fit_masks[k]])
        cols[k] = cols[k] / np.clip(shade, 0.4, 2.5)[:, None]
        sel = chin_zone & (wts[k] > 0.05)
        shade_chin.append(float(np.median(shade[sel])) if sel.any() else None)
    lin1 = coef[1:4]  # the linear band (y, z, x camera axes)
    light = np.array([lin1[2], lin1[0], lin1[1]]) / np.linalg.norm(lin1)
    sh_log = {"coef_lum": coef.round(5).tolist(), "light_dir_cam": light.round(3).tolist(), "fit_texels": len(A),
              "shade_chin_over_cheek": shade_chin}
    log(f"  SH illumination (luminance, one fit, {len(A)} texels): {np.round(coef, 3).tolist()} (1, y, z, x, xy, yz, "
        f"3z2-1, xz, x2-y2; camera axes); toward the light (x right, y down, z away) {np.round(light, 2).tolist()}; "
        f"shading chin/cheek per frame {[round(x, 2) if x else None for x in shade_chin]}")
    if debug is not None:
        for k, fr in enumerate(used):  # per-frame projected colour (linear) and weight
            dimg = np.zeros((size, size, 4), np.float32)
            dimg[has, :3], dimg[has, 3] = cols[k], wts[k]
            debug[fr] = dimg
    # gain-match every frame to the first (frontal) on texels both see well
    gains = []
    for k in range(len(cols)):
        both = (wts[0] > 0.1) & (wts[k] > 0.1)
        g = np.median(cols[0][both], 0) / np.maximum(np.median(cols[k][both], 0), 1e-6) if both.sum() > 2000 else np.ones(3)
        g = np.clip(g, 0.6, 1.6)
        cols[k] *= g
        gains.append(g)
        log(f"    gain of frame {used[k]} from {both.sum()} shared texels: {np.round(g, 3).tolist()}")
    log("  per-frame gains (linear RGB): " + ", ".join(f"{fr}:{np.round(g, 3).tolist()}" for fr, g in zip(used, gains)))
    wsum = wts.sum(0)
    blend = (cols * wts[..., None]).sum(0) / np.maximum(wsum, 1e-6)[:, None]
    # exposure: scale so the cheeks' luminance is avatar_prep's skin luminance (hue and detail from the photos)
    lum = blend @ np.array([0.2126, 0.7152, 0.0722])
    cheek = (wsum > 0.3) & (np.abs(P[:, 0]) > 0.035) & (np.abs(P[:, 0]) < 0.055) & (P[:, 2] > 1.64) & (P[:, 2] < 1.68)
    target = srgb_to_linear(np.asarray(skin_target, float)) @ np.array([0.2126, 0.7152, 0.0722])
    exposure = target / np.median(lum[cheek])
    blend *= exposure
    cheek_rgb = np.median(blend[cheek], 0)
    log(f"  exposure x{exposure:.3f}; cheek colour (sRGB) {np.round(linear_to_srgb(cheek_rgb) * 255).astype(int).tolist()}"
        f" vs avatar_prep skin {np.round(np.asarray(skin_target) * 255).astype(int).tolist()}")
    # his body tone: the de-lit cheek colour (the cleanest skin the photos show; at this exposure its luminance is
    # avatar_prep's). avatar_prep's body texture is multiplied by body_gain (head_apply.composite_skin) so arms, hands
    # and chest carry it. The photo neck (greyer and darker: shirt bounce, the jaw's shadow) is colour-corrected to
    # the same tone from the collar up to 1.56 m, easing off by the jaw (1.60 m), so it meets the body at the collar
    # and the photo face at the jaw without a step
    body_gain = np.clip(cheek_rgb / srgb_to_linear(np.asarray(skin_target, float)), 0.6, 1.5)
    body_lin = srgb_to_linear(np.asarray(skin_target, np.float32)) * body_gain
    neck_px = (wsum > 0.3) & on_neck & (P[:, 2] > 1.50) & (P[:, 2] < 1.56) & (P[:, 1] > 0.03)
    neck_rgb = np.median(blend[neck_px], 0)
    fix = np.clip(body_lin / neck_rgb, 0.6, 1.6)
    wn = np.where(on_neck, smoothstep(1.60, 1.56, P[:, 2]), 0.0)[:, None]
    blend *= 1 + (fix - 1) * wn
    log(f"  photo neck colour (sRGB) {np.round(linear_to_srgb(neck_rgb) * 255).astype(int).tolist()} corrected x"
        f"{np.round(fix, 3).tolist()}; body gain (linear RGB) {np.round(body_gain, 3).tolist()}")
    img = np.zeros((size, size, 3), np.float32)
    cov = np.zeros((size, size), np.float32)
    img[has], cov[has] = blend, np.clip(wsum / 0.15, 0, 1)
    seen = cov > 0.02
    filled = push_pull(np.where(seen[..., None], img, 0), np.where(seen, 1.0, 0.0))
    # far (> ~2 cm) from anything seen, unseen skin (back of the neck, behind the ears) is avatar_prep's skin colour
    # rather than the face's diffused stubble and shadow
    base = srgb_to_linear(base_skin[..., :3])
    detail = base / np.maximum(box_blur(base.astype(np.float32), 12), 1e-3)
    near_seen = np.clip(box_blur(seen.astype(np.float32), 40) * 4, 0, 1)[..., None]
    filled = filled * near_seen + body_lin * (1 - near_seen)
    # under the hair the unseen scalp is hair-coloured: the darkest seen texels' colour, by the scalp score
    seen_t = wsum > 0.1
    hair_rgb = np.median(blend[seen_t & (lum < np.percentile(lum[seen_t], 8))], 0)
    sc = np.zeros((size, size), np.float32)
    sc[has] = scalp(P)
    filled = filled * (1 - sc[..., None]) + hair_rgb * sc[..., None]
    c = np.clip(cov, 0, 1)[..., None]
    out = img * c + filled * (1 - c)
    # baked specular highlights (nose tip, forehead): luminance above 1.25x its 3 cm neighbourhood is compressed
    lum_t = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    local = box_blur(lum_t.astype(np.float32), 20)
    ratio = lum_t / np.maximum(local, 1e-4)
    squash = np.where(ratio > 1.25, (1.25 + 0.3 * (ratio - 1.25)) / ratio, 1.0)
    out = out * squash[..., None]
    # avatar_prep's skin detail (its texel / local mean, in the unseen parts only), so the fill is not flat
    out = out * (c + (1 - c) * np.clip(detail, 0.6, 1.4))
    # alpha: 1 on the head island; on the neck it fades out toward the collar (z 1.50 -> 1.545 m) into the body
    # texture (whose tone body_gain matches to the photo neck)
    alpha = np.zeros((size, size), np.float32)
    alpha[has] = np.where(on_neck, smoothstep(1.50, 1.545, P[:, 2]), 1.0)
    alpha = cv2.dilate(alpha, np.ones((5, 5), np.uint8))
    # bleed colours a few texels past the island edge (mip-mapping), keep alpha there
    out = push_pull(np.where(has[..., None], out, 0), has.astype(np.float32), levels=3)
    rgba = np.concatenate([linear_to_srgb(out), alpha[..., None]], -1)
    rows, cols_px = np.nonzero(has)  # texel (row from v = 0 up, column) of every P
    lum_out = out[has] @ np.array([0.2126, 0.7152, 0.0722])
    chin_cheek = float(np.median(lum_out[chin_zone]) / np.median(lum_out[cheek_zone]))
    f0 = cols_raw[0] @ lum_w  # the frontal frame's own pixels at the probe texels it sees
    seen0 = wts[0] > 0.05
    chin_cheek_photo = float(np.median(f0[chin_zone & seen0]) / np.median(f0[cheek_zone & seen0]))
    lum_blend = blend @ lum_w
    chin_cheek_blend = float(np.median(lum_blend[chin_zone & (wsum > 0.1)]) / np.median(lum_blend[cheek_zone & (wsum > 0.1)]))
    log(f"  chin/cheek luminance ratio: frontal photo {chin_cheek_photo:.3f}; de-lit albedo {chin_cheek:.3f} "
        f"(seen texels only {chin_cheek_blend:.3f})")
    neck_probe = on_neck & (P[:, 2] > 1.515) & (P[:, 2] < 1.545) & (P[:, 1] > 0.03)
    stats = {"coverage": float((cov[has] > 0.5).mean()), "frames": used, "gains": [g.tolist() for g in gains],
             "sh": sh_log, "chin_cheek_albedo": chin_cheek, "chin_cheek_photo": chin_cheek_photo,
             "probes": {k: np.stack([size - 1 - rows[m], cols_px[m]], 1) for k, m in  # PNG rows (top-down)
                        (("chin", chin_zone), ("cheek", cheek_zone), ("neck", neck_probe))},
             "exposure": float(exposure), "cheek_srgb": linear_to_srgb(cheek_rgb).tolist(),
             "hair_srgb": linear_to_srgb(hair_rgb).tolist(), "body_gain": body_gain.tolist(),
             "neck_srgb": linear_to_srgb(neck_rgb).tolist()}
    return rgba, stats, (P, has)
