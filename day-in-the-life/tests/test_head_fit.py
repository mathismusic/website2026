"""The photo-fitted head (blender/head_fit.py -> assets_src/head/): its outputs, and the core maths it relies on.

The output checks read the committed assets only (no video, MakeHuman assets, MediaPipe or Blender needed).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "blender"))
HEAD = ROOT / "assets_src" / "head"

import head_apply  # noqa: E402
import head_fit as hf  # noqa: E402
import head_frames  # noqa: E402
import head_glasses as hg  # noqa: E402
import head_hair as hh  # noqa: E402
import head_texture as ht  # noqa: E402


@pytest.fixture(scope="module")
def fit():
    return np.load(HEAD / "head_fit.npz")


def neighbours(tris, n):
    nb = [set() for _ in range(n)]
    for a, b, c in tris:
        nb[a].update((b, c)), nb[b].update((a, c)), nb[c].update((a, b))
    return nb


# ---------------------------------------------------------------- the offsets
def test_offsets_cover_every_base_vertex_in_both_units(fit):
    """One offset per hm08 base vertex (helpers included, so proxies follow), and the MakeHuman-unit offsets are
    exactly the metre offsets through avatar_prep's head transform (TO_AVATAR times the height scale)."""
    import avatar_prep as ap
    assert fit["offsets_mh"].shape == fit["offsets_m"].shape == (19158, 3)
    A = ap.TO_AVATAR * float(fit["scale"])
    np.testing.assert_allclose(fit["offsets_mh"] @ A.T, fit["offsets_m"], atol=1e-6)


def test_offsets_only_on_the_head(fit):
    """Only vertices above the neck base move; nothing below z = 1.53 m (shoulders, chest, the rest of the body)."""
    V, off = fit["basis_verts_m"], np.linalg.norm(fit["offsets_m"], axis=1)
    assert off.max() > 0.005  # the face did change
    assert off[V[:, 2] < 1.53].max() == 0
    moved = off > 1e-6
    assert V[moved, 2].min() > 1.53 and V[moved, 1].max() < 0.25 and np.abs(V[moved, 0]).max() < 0.11


def test_zero_at_the_neck_seam_and_rig_joints(fit):
    """The neck base (where the shirt collar and body are, z < 1.55) stays exactly where avatar_prep put it, and so do
    the joint cubes the rig uses (avatar.py checks its skeleton constants against them to 1 mm)."""
    V, off = fit["basis_verts_m"], np.linalg.norm(fit["offsets_m"], axis=1)
    assert off[(V[:, 2] < 1.55)].max() == 0
    assert off[fit["rig_joint_vertices"]].max() == 0
    assert off[np.argmax(np.where(np.arange(len(V)) < hf.N_BODY, V[:, 2], -1))] == 0  # the scalp top: height scale


def test_offsets_are_smooth(fit):
    """No vertex is displaced far from its neighbours' mean (no landmark spikes): under 6 mm everywhere, and the
    offsets are a few mm on average where they are non-zero."""
    off = fit["offsets_m"].astype(float)
    nb = neighbours(fit["basis_tris"], len(off))
    moved = np.flatnonzero(np.linalg.norm(off, axis=1) > 1e-6)
    lap = np.array([np.linalg.norm(off[i] - off[list(nb[i])].mean(0)) for i in moved if nb[i]])
    assert lap.max() < 0.006, f"max Laplacian {lap.max() * 1000:.1f} mm"
    assert np.linalg.norm(off[moved], axis=1).max() < 0.025


def test_fit_beats_the_rigid_base_head(fit):
    """Landmark reprojection (mean px per frame) drops on every frame, to under 6 px."""
    rigid, final = fit["err_rigid"][0], fit["err_final"][0]
    assert np.all(final < rigid) and final.max() < 6.0


def test_eyes_plausible(fit):
    """Eyeball centres symmetric and an adult interpupillary distance (the iris triangulation sets it)."""
    l, r = fit["eye_l"], fit["eye_r"]
    assert 0.055 < np.linalg.norm(l - r) < 0.070
    assert abs(l[0] + r[0]) < 1e-3 and abs(l[2] - r[2]) < 1e-3 and l[0] < 0 < r[0]  # his left is -X


def test_apply_offsets_matches_npz(fit, monkeypatch):
    """avatar_prep's hook adds exactly the stored offsets; head_fit switches it off (DISABLED) while it measures
    avatar_prep's own unfitted shape, so a re-fit never stacks offsets on offsets."""
    shaped = np.zeros((19158, 3))
    monkeypatch.setattr(head_apply, "DISABLED", False)
    np.testing.assert_array_equal(head_apply.apply_offsets(shaped, fit), fit["offsets_mh"])
    with pytest.raises(AssertionError):
        head_apply.apply_offsets(np.zeros((100, 3)), fit)
    monkeypatch.setattr(head_apply, "DISABLED", True)
    assert head_apply.apply_offsets(shaped, fit) is shaped


# ---------------------------------------------------------------- textures
def test_skin_texture_format():
    """2048^2 RGBA in the base UV layout: alpha over the head island and the neck at the top of the torso island
    only (the rest of the body, hands and feet untouched), a medium-brown face."""
    img = cv2.imread(str(HEAD / "head_skin.png"), cv2.IMREAD_UNCHANGED)
    assert img.shape == (2048, 2048, 4) and img.dtype == np.uint8
    a = img[..., 3] > 127
    assert 0.08 < a.mean() < 0.4
    assert not a[1000:, :1200].any()  # (rows top-down) torso below the collar, legs, hands, feet
    assert a[700:1100, 1500:1800].mean() > 0.9  # the face
    face = img[850:1250, 1700:1880, :3][..., ::-1].reshape(-1, 3).astype(float)  # mid-face: cheeks, nose, mouth
    r, g, b = np.median(face, 0)
    assert r > g > b and 60 < r < 200  # warm brown, not grey or saturated


def test_hair_texture_format():
    img = cv2.imread(str(HEAD / "head_hair.png"), cv2.IMREAD_UNCHANGED)
    assert img.shape[2] == 4 and max(img.shape[:2]) <= 2048
    hair = img[..., :3][img[..., 3] > 127].astype(float)
    assert hair.mean() < 80  # near-black / dark brown


# ---------------------------------------------------------------- hair and glasses meshes
def test_hair_and_glasses_present_and_on_the_head(fit):
    """Both meshes exist, index valid vertices, and sit on the head in the avatar rest frame: the hair over the scalp
    (no lower than the ears, within 14 cm of the head joint's axis), the glasses in front of the eyes and reaching
    back to the ears; head_parts follows the head joint."""
    j = fit["head_joint"]
    for name in ("hair", "glasses", "glasseslens"):
        v, t = fit[f"{name}_verts"], fit[f"{name}_tris"]
        assert len(t) > 50 and t.min() >= 0 and t.max() < len(v)
    hv = fit["hair_verts"]
    assert hv[:, 2].min() > j[2] - 0.06 and hv[:, 2].max() < 1.83 + 0.09
    assert np.abs(hv[:, 0]).max() < 0.14 and np.abs(hv[:, 1] - j[1]).max() < 0.16
    uv = fit["hair_uvs"]
    assert uv.min() >= 0 and uv.max() <= 1
    gv, eyes = fit["glasses_verts"], (fit["eye_l"] + fit["eye_r"]) / 2
    front = gv[gv[:, 1] > eyes[1]]
    assert len(front) > 0.5 * len(gv) and front[:, 1].max() < eyes[1] + 0.05
    assert abs(gv[:, 2].mean() - eyes[2]) < 0.03 and np.abs(gv[:, 0]).max() > 0.07  # temples reach the ears
    assert set(np.unique(fit["glasses_material"])) == {0, 1}
    J = {"head": j + [0, 0.01, 0]}
    parts = head_apply.head_parts(J, fit)
    np.testing.assert_allclose(parts["Hair"]["verts"] - fit["hair_verts"], np.tile([0, 0.01, 0], (len(hv), 1)), atol=1e-6)


def test_glasses_model_is_symmetric_and_closed():
    p = np.array([0.031, -0.012, 0.03, 0.055, 0.037, 0.008, 0.008, -0.005, 0.016, 9.0, 4.0, 0.002, 0.4])
    m = hg.model(p, np.array([-0.03, 0.13, 1.71]), np.array([0.03, 0.13, 1.71]))
    l, r = m["lens_l"], m["lens_r"]
    np.testing.assert_allclose(l * [-1, 1, 1], r, atol=1e-12)
    w = l[:, 0].max() - l[:, 0].min()
    assert abs(w - p[3] * np.cos(np.radians(p[10]))) < 0.003
    v, f = hg.tube([[0, 0, 0], [0, 0.01, 0], [0, 0.02, 0.001]], 0.001)
    assert np.isfinite(v).all() and f.max() < len(v)


# ---------------------------------------------------------------- core maths
def test_hlg_reference_white_and_black():
    """HLG 75% (reference white) maps to SDR white, 0 to black, and the curve is monotonic."""
    e = np.array([0, 0.25, 0.5, 0.75], np.float64)
    rgb16 = np.repeat((e * 65535).round().astype(np.uint16)[:, None, None], 3, 2)
    out = head_frames.hlg_to_srgb(rgb16)[:, 0, 0]
    assert out[0] == 0 and out[3] >= 240 and np.all(np.diff(out.astype(int)) > 0)


def test_raycast_and_barycentrics():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    T = np.array([[0, 1, 2]])
    tri, bary, dist = hf.raycast(np.array([[0.2, 0.3, 1.0], [2, 2, 1.0]]), np.array([[0, 0, -1.0], [0, 0, -1.0]]), V, T)
    assert tri.tolist() == [0, -1] and abs(dist[0] - 1) < 1e-12
    np.testing.assert_allclose(hf.surface_points(V, T, tri[:1], bary[:1]), [[0.2, 0.3, 0]], atol=1e-12)


def test_projection_and_look_at():
    """A camera looking at the avatar's face from +Y sees its left (-X) on the image right, up as image up."""
    K = hf.intrinsics()
    R, t = hf.look_at(np.array([0, 1.0, 1.7]), np.array([0, 0, 1.7]))
    uv = hf.project(K, R, t, np.array([[0, 0, 1.7], [-0.1, 0, 1.7], [0, 0, 1.8]]))
    np.testing.assert_allclose(uv[0], K[:2, 2])
    assert uv[1, 0] > uv[0, 0] and uv[2, 1] < uv[0, 1]


def test_procrustes_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    R = hf.rodrigues(np.array([0.1, -0.2, 0.3]))
    Rr, tr = hf.procrustes(X, X @ R.T + [1, 2, 3], np.ones(50))
    np.testing.assert_allclose(Rr, R, atol=1e-10)
    np.testing.assert_allclose(tr, [1, 2, 3], atol=1e-10)


def test_triangulation_recovers_a_3d_offset():
    """Landmarks seen from three cameras are placed back at their true 3D positions (light damping)."""
    K = hf.intrinsics()
    L = np.array([[0.0, 0, 0], [0.03, 0.01, 0.02]])
    true = L + [[0.002, -0.001, 0.003], [-0.001, 0.002, 0.0]]
    poses, uv = [], []
    for yaw in (-0.5, 0, 0.5):
        R = hf.rodrigues(np.array([0, yaw, 0]))
        t = np.array([0, 0, 0.4])
        poses.append(np.r_[[0, yaw, 0], t])
        uv.append(hf.project(K, R, t, true))
    d = hf.triangulate_residuals(L, np.array(poses), np.array(uv), K, np.ones(2), damping=1.0, iters=5)
    np.testing.assert_allclose(L + d, true, atol=2e-5)


def test_rbf_field_interpolates_and_decays():
    c = np.array([[0, 0, 0.0], [0.05, 0, 0]])
    v = np.array([[0.001, 0, 0], [0, 0.002, 0]])
    out = hf.rbf_field(c, v, np.vstack([c, [[1, 1, 1]]]), ridge=1e-9)
    np.testing.assert_allclose(out[:2], v, atol=1e-6)
    assert np.abs(out[2]).max() < 1e-12


def test_uv_raster_and_islands():
    uvs = np.array([[[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]], [[0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
                    [[0.7, 0.7], [0.9, 0.7], [0.7, 0.9]]])
    isl = ht.uv_islands(uvs)
    assert isl[0] == isl[1] != isl[2]
    tri, bary = ht.raster_uv(uvs[:1], 64)
    i, j = int(0.15 * 64), int(0.2 * 64)  # row from v, column from u
    assert tri[i, j] == 0
    p = uvs[0, 0] + bary[i, j, 0] * (uvs[0, 1] - uvs[0, 0]) + bary[i, j, 1] * (uvs[0, 2] - uvs[0, 0])
    np.testing.assert_allclose(p, ((j + 0.5) / 64, (i + 0.5) / 64), atol=1e-6)


def test_push_pull_fills_holes_smoothly():
    img = np.zeros((64, 64, 3), np.float32)
    w = np.zeros((64, 64), np.float32)
    img[:, :32], w[:, :32] = 1.0, 1.0
    out = ht.push_pull(img, w)
    np.testing.assert_allclose(out[:, :32], 1.0, atol=1e-6)  # known texels kept
    assert np.all(out[:, 32:] > 0.5)  # holes take the neighbours' colour


def test_hair_directions_and_cap():
    d, T, P = hh.directions(8, 16)
    np.testing.assert_allclose(np.linalg.norm(d, axis=-1), 1)
    np.testing.assert_allclose(d[0, 0], [0, 0, 1], atol=1e-12)
    cap = hh.thickness_cap(np.array([[0, 0, 1.0], [0, -1.0, 0], [1.0, 0, 0], [0, 1.0, 0.0]]))
    assert cap[0] > 0.03 and cap[1] < 0.02 and cap[2] < 0.02 and cap[3] < 0.015  # tall top, short back/sides/front


def test_skinned_parts_for_avatar_prep(fit):
    """head_parts_skinned gives avatar_prep parts: weights 100% on the MakeHuman head bone, per-corner UVs, and the
    glasses' two metals encoded in u (0.25 green, 0.75 grey) the way head_apply.glasses_object reads them back."""
    order = [("Root", None, "joint-ground", "joint-pelvis"), ("neck_01", "Root", "joint-neck", "joint-head"),
             ("head", "neck_01", "joint-head", "joint-head-2")]
    parts = head_apply.head_parts_skinned({"head": fit["head_joint"]}, order, fit)
    assert set(parts) == {"Hair", "Glasses", "GlassesLens"}
    for p in parts.values():
        assert p["W"].shape == (len(p["verts"]), 3) and np.all(p["W"][:, 2] == 1) and p["W"][:, :2].sum() == 0
        assert p["uvs"].shape == (len(p["tris"]), 3, 2)
    grey = parts["Glasses"]["uvs"][:, 0, 0] > 0.5
    np.testing.assert_array_equal(grey, fit["glasses_material"] == 1)


# ---------------------------------------------------------------- de-lighting
def _lum_at(img_rgb_lin, px):
    return img_rgb_lin[px[:, 0], px[:, 1]] @ np.array([0.2126, 0.7152, 0.0722])


def test_delit_chin_brighter_than_the_photo(fit):
    """The selfie's own shading (overhead office light: the chin and under-jaw in shadow) is divided out: on the
    same chin and cheek probe texels (MediaPipe 17/152 and 50/280, 1 cm), the albedo's chin/cheek luminance ratio is
    well above the frontal photo's (which the page's own lighting would otherwise darken a second time)."""
    img = cv2.imread(str(HEAD / "head_skin.png"), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0]].astype(np.float32) / 255
    lin = ht.srgb_to_linear(img)
    ratio = np.median(_lum_at(lin, fit["probe_chin"])) / np.median(_lum_at(lin, fit["probe_cheek"]))
    photo = float(fit["chin_cheek_photo"])
    assert ratio > 1.4 * photo and ratio > 0.3, (ratio, photo)


def test_neck_continuous_with_the_body_tone(fit):
    """Near the collar the photo neck carries the body's tone (avatar_prep's SKIN_TARGET times body_gain, which
    composite_skin applies to the whole body): within 12% per channel (linear), so there is no step at the collar."""
    import avatar_prep as ap
    img = cv2.imread(str(HEAD / "head_skin.png"), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0]].astype(np.float32) / 255
    neck = np.median(ht.srgb_to_linear(img)[fit["probe_neck"][:, 0], fit["probe_neck"][:, 1]], 0)
    body = ht.srgb_to_linear(np.asarray(ap.SKIN_TARGET, float)) * fit["body_gain"]
    np.testing.assert_allclose(neck, body, rtol=0.12)


def test_sh_basis():
    n = np.array([[0, 0, 1.0], [0, -1.0, 0]])
    np.testing.assert_allclose(ht.sh_basis(n), [[1, 0, 1, 0, 0, 0, 2, 0, 0], [1, -1, 0, 0, 0, 0, -1, 0, -1]])


# ---------------------------------------------------------------- the stock hair, fitted to him
@pytest.fixture(scope="module")
def stock():
    z = np.load(HEAD / "stock_hair_input.npz")
    return {"verts": z["verts"].astype(float), "tris": z["tris"], "uvs": z["uvs"]}


@pytest.fixture(scope="module")
def stock_fitted(fit, stock):
    return head_apply.stock_hair(stock, {"head": fit["head_joint"]}, fit)


def _head_and_cams(fit):
    V, T = fit["basis_verts_m"].astype(float) + fit["offsets_m"], fit["basis_tris"]
    cams = hf.frame_cameras(fit["poses"], fit["K"], [{"frame": int(f)} for f in fit["frames"]])
    return (V, T[(V[T][..., 2] > 1.5).all(1)]), cams


def test_stock_hair_matches_his_silhouettes(fit, stock, stock_fitted):
    """Projected into the 11 solved frames, the fitted stock hair's outline (above the brows, with the head) lies
    within 42 px on average of his photo silhouette (about 12 mm at the head's distance), and at least 5 px closer
    than the stock cut's, the looking-down frames (the ride's view from above) included."""
    head, cams = _head_and_cams(fit)
    sil = (fit["sil_roi"], fit["sil_points"], fit["sil_counts"])
    raw = hf.outline_error([head, (stock["verts"], stock["tris"])], cams, *sil)
    new = hf.outline_error([head, (stock_fitted["verts"], stock["tris"])], cams, *sil)
    assert np.nanmean(new) < 42 and np.nanmean(new) < np.nanmean(raw) - 5, (np.nanmean(raw), np.nanmean(new))
    down = [i for i, f in enumerate(fit["frames"]) if f in (76, 82, 113)]
    assert np.all(new[down] < raw[down])


def test_stock_hair_outside_the_scalp_and_on_the_head(fit, stock, stock_fitted):
    """Every fitted hair vertex is at least 1.4 mm out from the scalp along its direction from the head point, the
    hair stays on the head (a head-sized box above the neck: no more than 9 cm above the 1.83 m scalp top, 13 cm to
    either side), and only positions change."""
    c = fit["hair_grid_c"]
    v = stock_fitted["verts"]
    d = v - c
    r = np.linalg.norm(d, axis=1)
    theta, phi = head_apply._angles(d / r[:, None])
    tmax = np.radians(118)
    rs_grid = head_apply._fill_grid(fit["hair_grid_rs"], fit["hair_grid_rs"] > 0, 6)
    inside_grid = theta < tmax
    rs = head_apply._grid_sample(rs_grid, np.minimum(theta, tmax), phi, tmax)
    assert (r - rs)[inside_grid].min() > 0.0014
    j = fit["head_joint"]
    assert v[:, 2].min() > j[2] - 0.08 and v[:, 2].max() < 1.83 + 0.09
    assert np.abs(v[:, 0]).max() < 0.13 and -0.14 < v[:, 1].min() and v[:, 1].max() < 0.2
    assert stock_fitted["tris"] is stock["tris"] and stock_fitted["uvs"] is stock["uvs"]


def test_stock_hair_follows_a_moved_head(fit, stock):
    """If avatar_prep's head joint moves (another MACRO), the envelope moves with it: the fitted hair shifts by the
    same amount."""
    a = head_apply.stock_hair(stock, {"head": fit["head_joint"]}, fit)["verts"]
    shift = np.array([0, 0.004, -0.003])
    moved = dict(stock, verts=stock["verts"] + shift)
    b = head_apply.stock_hair(moved, {"head": fit["head_joint"] + shift}, fit)["verts"]
    np.testing.assert_allclose(b - shift, a, atol=1e-6)


def test_tint_hair_keeps_alpha_and_strand_detail():
    img = np.zeros((4, 4, 4))
    img[..., 3] = [[1, 1, 0, 0]] * 4
    img[..., :3] = np.linspace(0.2, 0.8, 16).reshape(4, 4, 1)
    out = head_apply.tint_hair(img, [0.1, 0.075, 0.07])
    np.testing.assert_array_equal(out[..., 3], img[..., 3])
    lum = out[..., :3] @ [0.3, 0.59, 0.11]
    assert np.all(np.diff(lum.ravel()) > 0)  # brighter strands stay brighter
    assert out[..., 0].max() <= 1 and np.all(out[..., 0] >= out[..., 2])
