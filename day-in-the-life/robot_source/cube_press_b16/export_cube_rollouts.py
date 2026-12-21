"""export_cube_rollouts.py <steps.npz> <scene.json> <out.npz>: a video_rollout.py --save_steps log of the FinrayCubeStack task
(Isaac Lab PhysX) as one pose array per step for every moving body, for 3D replay outside the sim.

Row t of an episode is the state the policy acted from at time t * dt (before step t's action); an episode of length L has rows
0..L-1 and its end (success, time-out) is detected after the action taken from row L-1. Poses are [x y z qx qy qz qw] in the
env frame (world minus the env origin; z up, metres; the robot base is the origin at the identity). Robot links are logged as
float16 (~0.5 mm, quaternions renormalised here); the cubes as float32."""
import sys
import numpy as np

src, scene_path, out = sys.argv[1:4]
z = np.load(src, allow_pickle=True)
c = {k: i for i, k in enumerate(z["cols"])}
S, L = z["steps"].astype(np.float64), z["lengths"]
links = z["links"].astype(np.float32)
links[..., 3:] /= np.linalg.norm(links[..., 3:], axis=-1, keepdims=True)
cube = lambda n: S[:, [c[f"{n}_{a}"] for a in ("x", "y", "z", "qx", "qy", "qz", "qw")]].astype(np.float32)  # noqa: E731
poses = np.concatenate([links, cube("red")[:, None], cube("green")[:, None]], axis=1)
robot = [str(b) for b in z["body_names"]]
start = np.r_[0, np.cumsum(L)[:-1]]
outcome = np.array([str(o) for o in z["outcome"]])

# press vs direct (behav_analysis.py, 2026-12-10): press = >= 3 rows at or after the first grip with red gripped (width < 45 mm),
# within 46 mm of green in xy and its centre < 36 mm above green's (red's bottom below green's top)
strategy = []
for e in range(len(L)):
    E = S[start[e]:start[e] + L[e]]
    w = 1000 * E[:, c["width"]]
    g = np.nonzero(w < 45)[0]
    if not len(g):
        strategy.append("never gripped")
        continue
    xy = 1000 * np.hypot(E[:, c["red_x"]] - E[:, c["green_x"]], E[:, c["red_y"]] - E[:, c["green_y"]])
    dz = 1000 * (E[:, c["red_z"]] - E[:, c["green_z"]])
    side = (np.arange(len(E)) >= g[0]) & (w < 45) & (xy < 46) & (dz < 36)
    strategy.append("press" if side.sum() >= 3 else "direct")
strategy = np.array(strategy)

ok = np.nonzero((outcome == "success") & (strategy == "press"))[0]
featured = ok[np.argsort(np.abs(L[ok] - np.median(L[ok])), kind="stable")[:3]]  # the 3 press successes nearest the median length

np.savez_compressed(out, poses=poses, body_names=np.array(robot + ["red_cube", "green_cube"]),
                    mesh_keys=np.array([f"robot/{b}" for b in robot] + ["red", "green"]), ep_start=start, ep_len=L,
                    outcome=outcome, strategy=strategy, featured=featured, dt=float(z["policy_dt"]),
                    reads_left=S[:, c["reads_left"]].astype(np.int16), gripper_width=S[:, c["width"]].astype(np.float32),
                    checkpoint=str(z["checkpoint"]), budget=int(z["budget"]), source=src, scene=scene_path)
print(f"{out}: {len(L)} episodes, {len(S)} rows, poses {poses.shape}; outcomes {dict(zip(*np.unique(outcome, return_counts=True)))}; "
      f"strategy {dict(zip(*np.unique(strategy, return_counts=True)))}; press successes {len(ok)}; featured {featured.tolist()} "
      f"(lengths {L[featured].tolist()}, press-success median {np.median(L[ok]):.0f})")
