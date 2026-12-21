"""export_pour_rollouts.py <out dir> <fast dir> [<fast dir> ...]: video_rollout_freemix.py --fast recordings of the fr3_pour task
(Isaac Lab PhysX) as one pose array per row for every moving body, plus the pour model's water, for 3D replay outside the sim.
Writes <out dir>/pour_rollouts.npz and <out dir>/scene_meshes.json.

The recording (recording.npz: rec (rows, envs, F), lengths (envs,)) has row 0 = the reset state and row k = the state after
policy step k, taken in _get_dones (after the physics, the water step and the success / failure checks, before the auto-reset).
Env e's first episode is rows 0 .. lengths[e]; later rows of that env are its next episode and are not exported.
The recorded read flag and held-read ghost at row k describe the observation step k's action was chosen from (taken at row
k - 1; row 0 repeats the reset read): exported shifted by one row, so read_landed[k] / ghost_*[k] describe the observation made
at row k. The terminal row has no observation of its own episode: read_landed = 0 there, the ghost keeps its last value."""
import json
import os
import sys

import numpy as np

out, srcs = sys.argv[1], sys.argv[2:]


def layout(n_bodies: dict, reads: bool) -> dict:
    """fr3_pour_fast_page.row_layout (stage17_20261122), copied: each field's (start, width) in a recording row."""
    w = [(f"{k}_links", 7 * n) for k, n in n_bodies.items()]
    w += [("beaker", 7), ("tube", 7), ("water", 4), ("level", 2), ("jet_p0", 3), ("jet_v0", 3), ("jet_q", 1), ("jet_t", 1),
          ("contact_n", 1), ("clearance_m", 1)]
    if reads:
        w += [("ghost_beaker", 7), ("ghost_tube", 7), ("read", 1)]
    lay, s = {}, 0
    for name, n in w:
        lay[name] = (s, n)
        s += n
    return lay


cols = {k: [] for k in ("poses", "water", "level", "jet_p0", "jet_v0", "jet_q", "jet_t", "contact_n", "arm_clearance_m",
                        "read_landed", "ghost_beaker", "ghost_tube")}
ep = {k: [] for k in ("ep_len", "outcome", "free_reads", "start_index", "source")}
scene0 = None
for src in srcs:
    z = np.load(os.path.join(src, "recording.npz"))
    rec, lengths = z["rec"], z["lengths"]
    scene = json.load(open(os.path.join(src, "scene.json")))
    meta = json.load(open(os.path.join(src, "outcomes.json")))
    if scene0 is None:
        scene0 = scene
    assert scene["body_names"] == scene0["body_names"] and scene["meshes"] == scene0["meshes"], f"{src}: another scene"
    lay = layout({k: len(v) for k, v in scene["body_names"].items()}, bool(scene.get("reads")))
    assert rec.shape[2] == max(s + n for s, n in lay.values()), f"{src}: row width {rec.shape[2]}"
    robots = list(scene["body_names"])
    for e in range(rec.shape[1]):
        L = int(lengths[e])
        assert meta["episodes"][e]["steps"] == L
        r = rec[: L + 1, e].astype(np.float64)
        g = lambda name: r[:, lay[name][0]: lay[name][0] + lay[name][1]]  # noqa: E731
        poses = np.concatenate([g(f"{k}_links").reshape(L + 1, -1, 7) for k in robots] + [g("beaker")[:, None], g("tube")[:, None]], 1)
        qn = np.linalg.norm(poses[..., 3:], axis=-1)
        assert np.abs(qn - 1).max() < 1e-4, f"{src} env {e}: quaternion norm off by {np.abs(qn - 1).max():.1e}"
        poses[..., 3:] /= qn[..., None]
        flag, gb, gt = g("read")[:, 0], g("ghost_beaker"), g("ghost_tube")
        assert flag[0] == 1 and flag[1] == 1 and np.array_equal(gb[0], gb[1]), f"{src} env {e}: rows 0 and 1 should repeat the reset read"
        landed = np.r_[flag[1:], 0.0]
        gb, gt = np.r_[gb[1:], gb[-1:]], np.r_[gt[1:], gt[-1:]]
        cols["poses"].append(poses.astype(np.float32))
        cols["water"].append(g("water").astype(np.float32))
        cols["level"].append(g("level").astype(np.float32))
        cols["jet_p0"].append(g("jet_p0").astype(np.float32))
        cols["jet_v0"].append(g("jet_v0").astype(np.float32))
        cols["jet_q"].append(g("jet_q")[:, 0].astype(np.float32))
        cols["jet_t"].append(g("jet_t")[:, 0].astype(np.float32))
        cols["contact_n"].append(g("contact_n")[:, 0].astype(np.float32))
        cols["arm_clearance_m"].append(g("clearance_m")[:, 0].astype(np.float32))
        cols["read_landed"].append(landed.astype(np.int8))
        cols["ghost_beaker"].append(gb.astype(np.float32))
        cols["ghost_tube"].append(gt.astype(np.float32))
        ep["ep_len"].append(L + 1)
        ep["outcome"].append(meta["episodes"][e]["outcome"])
        ep["free_reads"].append(int(meta["pin_free"]))
        ep["start_index"].append(e)
        ep["source"].append(f"{os.path.basename(os.path.normpath(src))} env {e}")
    print(f"{src}: {rec.shape[1]} episodes, rows per episode {int(lengths.min()) + 1}..{int(lengths.max()) + 1}, "
          f"checkpoint {meta['checkpoint']}, f = {meta['pin_free']}, actor {meta['actor']}")

robots = list(scene0["body_names"])
body_names = [b for k in robots for b in scene0["body_names"][k]] + ["beaker", "tube"]
mesh_keys = [f"{k}/{b}" for k in robots for b in scene0["body_names"][k]] + ["beaker", "tube"]
ep_len = np.array(ep["ep_len"])
ep_start = np.r_[0, np.cumsum(ep_len)[:-1]]
free = np.array(ep["free_reads"])
start_index = np.array(ep["start_index"])
contact_steps = np.array([int((c > 0).sum()) for c in cols["contact_n"]])

# featured: 3 cold starts, each shown at f = 0 and f = 16 (same start, same checkpoint): the starts whose f = 0 length is nearest
# the f = 0 median, among those that touch at both f
f0 = np.nonzero(free == 0)[0]
both = [e for e in f0 if contact_steps[e] > 0 and contact_steps[np.nonzero((free == 16) & (start_index == start_index[e]))[0][0]] > 0]
both = np.array(both)
med = np.median(ep_len[f0])
starts = start_index[both[np.argsort(np.abs(ep_len[both] - med), kind="stable")[:3]]]
featured = np.array([np.nonzero((free == f) & (start_index == s))[0][0] for s in starts for f in (0, 16)])

cat = {k: np.concatenate(v) for k, v in cols.items()}
np.savez_compressed(os.path.join(out, "pour_rollouts.npz"), **cat, body_names=np.array(body_names), mesh_keys=np.array(mesh_keys),
                    ep_start=ep_start, ep_len=ep_len, outcome=np.array(ep["outcome"]), free_reads=free, start_index=start_index,
                    contact_steps=contact_steps, featured=featured, dt=float(scene0["dt"]), source=np.array(ep["source"]))

meshes = [dict(m, body="static" if m["body"] == "table" else m["body"]) for m in scene0["meshes"]]
assert scene0["table"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "the table is not at the env-frame identity"
json.dump({"mesh_q": 5e-5, "camera": {"pos": [1.63, 0.5, 0.93], "target": [0.43, 0.5, 0.49], "hfov_deg": 52.0, "aspect": "16:9"},
           "camera_close": dict(scene0["camera"], aspect="16:9"), "body_names": body_names, "mesh_keys": mesh_keys, "g": scene0["g"],
           "vessels": scene0["vessels"], "ghosts": scene0["ghosts"], "meshes": meshes},
          open(os.path.join(out, "scene_meshes.json"), "w"))
print(f"{out}: {len(ep_len)} episodes, {int(ep_len.sum())} rows, poses {cat['poses'].shape}; outcomes "
      f"{dict(zip(*np.unique(ep['outcome'], return_counts=True)))}; featured {featured.tolist()} (starts {starts.tolist()}, "
      f"rows {ep_len[featured].tolist()}, f = 0 median {med:.0f}); touch {int((contact_steps > 0).sum())}/{len(ep_len)}")
