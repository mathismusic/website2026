"""Apply the photo-fitted head (assets_src/head/, made by head_fit.py) inside avatar_prep.py. numpy only (plus bpy
for images, as avatar_prep), so it runs in Blender's Python.

Wiring in avatar_prep.py:
  1. prepare(): right after `shaped = shape(base, data / "targets", MACRO, FACE)`:
         shaped = head_apply.apply_offsets(shaped)
     The offsets are per base-mesh vertex (all 19158, helpers included) in MakeHuman units, so everything
     avatar_prep derives from `shaped` follows the fitted face: the proxies (eyes, lashes), the eye and mouth joints
     (the joint cubes the rig uses do not move, so avatar.py's skeleton constants still hold), the head split and the
     landmarks. The scalp top is untouched, so the 1.83 m height scale is the same.
  2. main(), after paint_beard:   skin = head_apply.composite_skin(skin)
     The body's tone is brought to his photo neck (body_gain), then the photo head and neck are laid over it. Both
     the Body and the Head parts read skin.jpg (the Head/Body split runs through the chin), so it has to be the shared
     texture.
  3. main(), after fluff_hair:   parts.update(head_apply.head_parts_skinned(J, order))
     replaces the MakeHuman short02 hair with the fitted hair and adds the glasses (all weighted 100% to the head
     bone), and after the texture loop:   head_apply.write_textures(OUT)
     (hair.png <- head_hair.png; eyes.png's sclera toned down and iris darkened; lashes.png shortened and darkened).
In avatar.py: Brows and Beard leave PARTS/MATERIALS (the photo skin has his brows and stubble) and the procedural
glasses give way to the fitted ones:  attach(head_apply.glasses_object(data, mesh_object, plain), arm, "head").
"""
from pathlib import Path

import numpy as np

HEAD = Path(__file__).resolve().parent.parent / "assets_src" / "head"
DISABLED = False  # head_fit.py sets this while it measures avatar_prep's own (unfitted) shape


def load(path=HEAD / "head_fit.npz"):
    return np.load(path)


def apply_offsets(shaped, data=None):
    """MakeHuman-space base vertices (avatar_prep.shape's output, decimetres, Y-up) + the fitted head offsets."""
    if DISABLED:
        return shaped
    data = load() if data is None else data
    off = data["offsets_mh"]
    assert shaped.shape == off.shape, f"base mesh has {len(shaped)} vertices, the head fit {len(off)}"
    return shaped + off


def _load(path):
    import bpy  # images through Blender, as avatar_prep does (rows bottom-up, 8-bit images come back sRGB-encoded)
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def _save(arr, path):
    import bpy
    h, w = arr.shape[:2]
    img = bpy.data.images.new(Path(path).stem, w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def composite_skin(skin, data=None, head=None):
    """skin: (h, w, 4) float RGBA texture as avatar_prep handles them (rows bottom-up like UV v, sRGB values).
    The whole texture is multiplied (in linear light) by body_gain, which takes avatar_prep's skin tone to his photo
    neck's, then the photo head and neck are blended in by their alpha (1 on the head island and the neck, fading
    out toward the collar)."""
    data = load() if data is None else data
    head = _load(HEAD / "head_skin.png") if head is None else head
    assert head.shape[:2] == skin.shape[:2], "head_skin.png must match the skin texture's size"
    out = skin.copy()
    out[..., :3] = _srgb(_lin(skin[..., :3]) * data["body_gain"])
    a = head[..., 3:]
    out[..., :3] = out[..., :3] * (1 - a) + head[..., :3] * a
    return out


def tone_eyes(img):
    """MakeHuman's brown eye texture (RGBA in [0, 1], sRGB): the bright sclera toned down and warmed (it glared
    between his photo lids), the reddish iris darkened toward his dark brown."""
    rgb = img[..., :3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sclera = np.clip((mn - 0.45) / 0.15, 0, 1) * np.clip((0.2 - (mx - mn)) / 0.1, 0, 1)
    iris = np.clip((mx - mn - 0.15) / 0.1, 0, 1)
    lin = _lin(rgb)
    lin = lin * (1 - sclera[..., None]) + lin * np.array([0.55, 0.50, 0.45]) * sclera[..., None]
    lin = lin * (1 - iris[..., None]) + lin.mean(-1, keepdims=True) * np.array([0.9, 0.55, 0.35]) * iris[..., None]
    out = img.copy()
    out[..., :3] = _srgb(lin)
    return out


def tone_lashes(img):
    """MakeHuman's lash cards are long; with less alpha only their dense roots pass the 0.5 clip: shorter, sparser,
    and a little darker."""
    out = img.copy()
    out[..., 3] = np.clip(img[..., 3] * 0.55, 0, 1)
    out[..., :3] = img[..., :3] * 0.7
    return out


def tint_hair(img, colour):
    """A stock hair card texture (RGBA in [0, 1], sRGB) recoloured to his hair colour (sRGB), its light/dark strand
    detail and its alpha kept."""
    rgb, a = img[..., :3], img[..., 3]
    lum = rgb @ np.array([0.3, 0.59, 0.11])
    mean = lum[a > 0.5].mean()
    out = img.copy()
    out[..., :3] = np.clip(np.asarray(colour) * (lum / mean)[..., None] ** 1.1, 0, 1)
    return out


def write_textures(out_dir, stock_hair=False, data=None):
    """After avatar_prep's texture loop: eyes.png and lashes.png toned, and hair.png either replaced by the fitted
    shell's atlas (stock_hair=False) or, for a stock hair, the stock card texture avatar_prep wrote tinted to his
    photo hair colour (stock_hair=True)."""
    import shutil
    out_dir = Path(out_dir)
    if stock_hair:
        data = load() if data is None else data
        _save(tint_hair(_load(out_dir / "hair.png"), data["hair_colour_srgb"]), out_dir / "hair.png")
    else:
        shutil.copyfile(HEAD / "head_hair.png", out_dir / "hair.png")
    _save(tone_eyes(_load(out_dir / "eyes.png")), out_dir / "eyes.png")
    _save(tone_lashes(_load(out_dir / "lashes.png")), out_dir / "lashes.png")


def head_parts(J, data=None):
    """{"Hair", "Glasses", "GlassesLens"}: {"verts" (avatar rest frame, m), "tris", "uvs" (per corner) or None}.
    Hair: head_hair.png, alpha MASK, double-sided, rough (~0.8). Glasses: metal (metallic ~0.8, roughness ~0.35),
    "material" per triangle: 0 = green upper rims/bars/temples, 1 = grey lower rims, linear colours in "colours".
    GlassesLens: faint (alpha ~0.05-0.1 BLEND). All are rigid on the head bone. They were fitted with the head joint
    at data["head_joint"]; if avatar_prep's head joint has since moved (another MACRO), they are translated with it
    (re-running head_fit.py is the proper fix: the face offsets are relative to avatar_prep's current shape)."""
    data = load() if data is None else data
    shift = np.asarray(J["head"]) - data["head_joint"]
    out = {}
    for name in ("Hair", "Glasses", "GlassesLens"):
        key = name.lower()
        out[name] = {"verts": data[f"{key}_verts"] + shift, "tris": data[f"{key}_tris"],
                     "uvs": data[f"{key}_uvs"] if f"{key}_uvs" in data.files else None}
    out["Glasses"]["material"] = data["glasses_material"]
    out["Glasses"]["colours"] = data["glasses_colours"]
    return out


def head_parts_skinned(J, order, data=None, hair=True):
    """head_parts as avatar_prep parts: each also gets "W", MakeHuman bone weights 1 on the head bone (rigid with the
    head). The glasses' two metals are told apart by their UVs (u = 0.25 green, 0.75 grey); the lens has none.
    hair=False leaves the fitted shell out (avatar_prep keeps its stock hair proxy, fitted by stock_hair)."""
    parts = head_parts(J, data)
    if not hair:
        parts.pop("Hair")
    head = [i for i, (name, *_) in enumerate(order) if name == "head"][0]
    out = {}
    for name, p in parts.items():
        W = np.zeros((len(p["verts"]), len(order)))
        W[:, head] = 1
        uvs = p["uvs"]
        if name == "Glasses":
            uvs = np.zeros((len(p["tris"]), 3, 2)) + 0.5
            uvs[..., 0] = np.where(p["material"] == 0, 0.25, 0.75)[:, None]
        elif uvs is None:
            uvs = np.zeros((len(p["tris"]), 3, 2))
        out[name] = {"verts": np.asarray(p["verts"], float), "tris": np.asarray(p["tris"]), "uvs": uvs, "W": W}
    return out


def glasses_object(data, mesh_object, plain):
    """avatar.py's "Glasses" object from avatar_mesh.npz's Glasses / GlassesLens arrays (avatar rest frame), with
    avatar.py's own helpers passed in: green upper rims/bars/temples, grey lower rims (told apart by u < 0.5), a faint
    lens. Attach it to the head bone as before:  attach(head_apply.glasses_object(data, mesh_object, plain), arm,
    "head")."""
    v, t, uv = data["Glasses_verts"], data["Glasses_tris"], data["Glasses_uvs"]
    lv, lt = data["GlassesLens_verts"], data["GlassesLens_tris"]
    colours = load()["glasses_colours"]
    obj = mesh_object("Glasses", np.vstack([v, lv]), np.vstack([t, lt + len(v)]))
    obj.data.materials.append(plain("GlassesFrame", tuple(colours[0]), 0.35))
    obj.data.materials.append(plain("GlassesRim", tuple(colours[1]), 0.35))
    obj.data.materials.append(plain("GlassesLens", (0.55, 0.6, 0.65), 0.05, alpha=0.1))
    index = np.r_[(uv[:, 0, 0] > 0.5).astype(int), np.full(len(lt), 2)]
    obj.data.polygons.foreach_set("material_index", index)
    obj.data.polygons.foreach_set("use_smooth", index < 2)
    return obj


# ---------------------------------------------------------------- a stock MakeHuman hair, fitted to his silhouettes
STOCK_HAIR = "short01"  # closest of short01-04 to his hair (see head_fit's report): tousled top, tight sides,
                        # forehead clear; avatar_prep's PROXIES["Hair"] / TEXTURES["hair.png"] point at it


def _angles(d, theta_max=None):
    """(theta from +Z, phi from +Y toward -X) of unit directions; theta clamped to theta_max if given."""
    theta = np.arccos(np.clip(d[:, 2], -1, 1))
    phi = np.arctan2(-d[:, 0], d[:, 1]) % (2 * np.pi)
    return (theta if theta_max is None else np.minimum(theta, theta_max)), phi


def _grid_sample(a, theta, phi, theta_max):
    """Bilinear sample of a (theta, phi) grid (phi wraps), as head_hair.grid_sample."""
    nt, nph = a.shape
    ti = np.clip(theta / theta_max * (nt - 1), 0, nt - 1.001)
    pj = (phi / (2 * np.pi) * nph) % nph
    i, j = ti.astype(int), pj.astype(int)
    fi, fj = ti - i, pj - j
    j2 = (j + 1) % nph
    return (a[i, j] * (1 - fi) * (1 - fj) + a[i + 1, j] * fi * (1 - fj) + a[i, j2] * (1 - fi) * fj
            + a[i + 1, j2] * fi * fj)


def _fill_grid(a, known, passes):
    """Fill the unknown cells of a (theta, phi) grid from the mean of their known neighbours, ring by ring (phi
    wraps); known cells keep their values."""
    a, known = np.where(known, a, 0.0), known.astype(float)
    for _ in range(passes):
        num = sum(np.roll(np.pad(a * known, ((1, 1), (0, 0)), mode="edge"), (di, dj), (0, 1))[1:-1]
                  for di in (-1, 0, 1) for dj in (-1, 0, 1))
        den = sum(np.roll(np.pad(known, ((1, 1), (0, 0)), mode="edge"), (di, dj), (0, 1))[1:-1]
                  for di in (-1, 0, 1) for dj in (-1, 0, 1))
        new = (known == 0) & (den > 0)
        a = np.where(new, num / np.maximum(den, 1e-9), a)
        known = np.maximum(known, new.astype(float))
    return a


def _envelope_cap(shape, tmax=np.radians(118)):
    """Most hair thickness allowed above the scalp by direction, where the visual hull does not close (no frame sees
    the back or the top-back) or is loose: 6 cm on top, 3 cm at the upper sides, 1.2 cm round the ears and below,
    40% less toward the back (a short back and nape, no ledge at the neckline)."""
    th = np.linspace(0, tmax, shape[0])[:, None] * np.ones((1, shape[1]))
    ph = np.linspace(0, 2 * np.pi, shape[1], endpoint=False)[None, :] * np.ones((shape[0], 1))
    up, fwd = np.cos(th), np.sin(th) * np.cos(ph)
    s = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))
    cap = 0.012 + 0.018 * s(-0.1, 0.35, up) + 0.03 * s(0.4, 0.85, up)
    return cap * (1 - 0.4 * s(-0.3, -0.7, fwd))


def stock_hair(part, J, data=None, coarse=3, min_height=0.003, floor=0.0015):
    """avatar_prep's fitted stock hair proxy (dict with "verts" in the avatar rest frame) fitted to his hair, keeping
    its cards and their layering. First its front edge is brought down to his hairline (over the front, each
    meridian from the crown is stretched so the edge reaches the hairline the photos show, at most 12 degrees).
    Then it is pushed and pulled onto his hair's envelope: per direction from the head point, every vertex's height
    above the scalp is scaled by (his hair's outer radius - scalp) / (the stock hair's outer radius - scalp), both
    smooth fields over directions (his: the visual hull of his silhouettes in all frames (head_fit), capped where
    no frame closes it (_envelope_cap); the stock one from the proxy's outermost vertices, on a 3x coarser grid,
    gap-filled and
    max-filtered). Scale factors are clamped to [0.5, 3], heights soft-capped at his envelope (tanh), and no vertex
    ends closer than `floor` to the scalp. Returns a new part dict (same triangles, UVs and weights)."""
    data = load() if data is None else data
    tmax = np.radians(118)  # head_hair.THETA_MAX
    shift = np.asarray(J["head"]) - data["head_joint"]
    c = data["hair_grid_c"] + shift
    rs_grid = data["hair_grid_rs"]
    ok = rs_grid > 0
    rs_grid = _fill_grid(rs_grid, ok, 6)
    target = rs_grid + np.maximum(np.minimum(data["hair_grid_hull"], _envelope_cap(rs_grid.shape)), min_height)
    v = np.asarray(part["verts"], float)
    dv = v - c
    r = np.linalg.norm(dv, axis=1)
    d = dv / r[:, None]
    theta, phi = _angles(d)  # true angles; the grids are sampled at min(theta, tmax)
    rs = _grid_sample(rs_grid, theta, phi, tmax)
    # 1. bring the front edge down to his hairline (where the photo skin's hair starts, which the stock cut stops short
    # of): over the front, stretch each meridian (crown fixed) so the hair's edge reaches the hairline, keeping every
    # vertex's height above the scalp
    region = data["hair_grid_region"]
    nt, nph = region.shape
    th_axis = np.linspace(0, tmax, nt)
    hairline = np.array([th_axis[np.flatnonzero(region[:, j] > 0.5).max()] if (region[:, j] > 0.5).any() else 0
                         for j in range(nph)])
    bins = np.round(phi / (2 * np.pi) * nph).astype(int) % nph
    edge = np.zeros(nph)
    np.maximum.at(edge, bins, theta)
    front = np.cos(np.linspace(0, 2 * np.pi, nph, endpoint=False))  # 1 straight ahead, <= 0 at the sides and back
    gap = np.clip(hairline - edge, 0, np.radians(12)) * np.clip((front - 0.2) / 0.5, 0, 1)
    gap = sum(np.roll(gap, k) for k in range(-4, 5)) / 9
    stretch = 1 + gap[bins] / np.maximum(edge[bins], 1e-3)
    moved = stretch > 1 + 1e-9
    height = r - rs
    theta = np.where(moved, np.minimum(theta * stretch, tmax), theta)
    d = np.where(moved[:, None], np.stack([-np.sin(theta) * np.sin(phi), np.sin(theta) * np.cos(phi), np.cos(theta)], 1), d)
    rs = _grid_sample(rs_grid, theta, phi, tmax)
    r = np.where(moved, rs + height, r)
    # 2. the envelope: heights above the scalp scaled toward his silhouettes
    nt, nph = rs_grid.shape[0] // coarse, rs_grid.shape[1] // coarse  # the stock hair's envelope, coarser
    ti = np.round(np.minimum(theta, tmax) / tmax * (nt - 1)).astype(int)  # the nodes _grid_sample interpolates
    pj = np.round(phi / (2 * np.pi) * nph).astype(int) % nph
    env = np.full((nt, nph), -np.inf)
    np.maximum.at(env, (ti, pj), r)
    env = _fill_grid(env, np.isfinite(env), 12)
    env = np.maximum.reduce([np.roll(np.pad(env, ((1, 1), (0, 0)), mode="edge"), (di, dj), (0, 1))[1:-1]
                             for di in (-1, 0, 1) for dj in (-1, 0, 1)])  # the envelope: a max, not a mean
    stock = _grid_sample(env, theta, phi, tmax)
    stock_h = np.maximum(stock - rs, min_height)
    target_h = np.maximum(_grid_sample(target, theta, phi, tmax) - rs, min_height)
    k = np.clip(target_h / stock_h, 0.5, 3.0)
    k = 1 + (k - 1) * np.clip((tmax - theta) / np.radians(8), 0, 1)  # beyond the grid (low nape): left as fitted
    h_new = np.maximum(r - rs, 0) * k
    knee = 0.85 * target_h  # soft cap: unchanged up to 85% of his envelope, then easing into it (nothing pokes past)
    h_new = np.where(h_new < knee, h_new, knee + (target_h - knee) * np.tanh((h_new - knee) / (target_h - knee)))
    r_new = rs + np.maximum(h_new, floor)
    out = dict(part)
    out["verts"] = c + r_new[:, None] * d
    return out
