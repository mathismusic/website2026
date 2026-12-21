"""export_tarm_rollout.py <rigid_body_state.pkl> <out.npz>: the logger's per-call records -> the website npz.
The player records once after env_reset and once after every env step. Two kinds of raw record are dropped:
  - raw row 0, the state before the first reset (its reset is applied inside the first step);
  - the record of each later env_reset call, which repeats the done row (env_reset does not step; same control_steps).
Kept row k of an episode is the state after k+1 physics steps from that episode's reset state (progress_buf = k+1 unless a success
reset the counter). An episode's last row is its done row (reset_buf = 1): still the old episode, its reset is applied at the start
of the next step. `raw_index` maps each kept row to the logger's call index, which is also the sim camera frame number."""
import json
import pickle
import sys

import numpy as np

src, out = sys.argv[1:3]
d = pickle.load(open(src, "rb"))
m = d["meta"][0]
cs = np.array(d["control_steps"])
keep = np.ones(len(cs), bool)
keep[0] = False
keep[1:][np.diff(cs) == 0] = False
raw = np.flatnonzero(keep)
assert np.all(np.diff(cs[raw]) == 1), "kept rows must be consecutive env steps"
col = {k: np.asarray(d[k])[raw] for k in ("poses", "goal", "dof_pos", "done", "goal_reset", "progress", "successes", "tol")}
done = col["done"].astype(bool)
ends = np.flatnonzero(done)
starts = np.r_[0, ends[:-1] + 1]
if not done[-1]:                       # a trailing partial episode (no done row) is kept but flagged
    starts, ends = np.r_[starts, ends[-1] + 1], np.r_[ends, len(done) - 1]
complete = done[ends]
ep_succ = col["successes"][ends].astype(int)
goal_hits = np.array([int(col["goal_reset"][s:e + 1].sum()) for s, e in zip(starts, ends)])
names = list(m["body_names"])
table_row = names.index("table_object/box")
mesh_keys = ["" if i == table_row else n for i, n in enumerate(names)]
cands = [i for i in range(len(starts) - 1) if complete[i]]          # complete and followed by another episode (reset visible)
featured = max(cands, key=lambda i: (ep_succ[i], -(ends[i] - starts[i]))) if cands else 0
np.savez_compressed(
    out, poses=col["poses"].astype(np.float32), body_names=np.array(names), mesh_keys=np.array(mesh_keys),
    ep_start=starts, ep_len=ends - starts + 1, ep_complete=complete, ep_successes=ep_succ, featured=np.array([featured]),
    done=done, goal_reset=col["goal_reset"].astype(bool), successes=col["successes"].astype(np.int16),
    progress=col["progress"].astype(np.int16), success_tolerance=col["tol"].astype(np.float32),
    goal=col["goal"].astype(np.float32), dof_pos=col["dof_pos"].astype(np.float32), raw_index=raw,
    dt=np.float64(m["dt"]), object_asset=np.array(m["object_asset_file"]), object_scale=np.array(m["object_scale"]),
    object_base_size=np.float64(m["object_base_size"]), table_pose=col["poses"][0, table_row].astype(np.float64),
    arm_root_states=np.array(m["arm_root_states"]), env_origin=np.array(m["env_origin"]),
    camera=np.array(json.dumps(m["camera"])))   # JSON text ("null" if the run had no camera)
print(f"{out}: {len(raw)} rows (raw {len(cs)}), {len(starts)} episodes, lengths {list(ends - starts + 1)}, "
      f"successes {list(ep_succ)} (goal hits {list(goal_hits)}), complete {list(complete)}, featured {featured}, "
      f"tolerance {np.unique(col['tol'])}, dt {m['dt']}")
