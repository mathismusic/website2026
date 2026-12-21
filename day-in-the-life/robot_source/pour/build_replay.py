"""build_replay.py <pour_rollouts.npz> <scene_meshes.json> <out.html> [episode ...]: a self-contained three.js replay
(replay_template.html) of the given episodes (default: the export's featured ones). Opens from file:// (no fetch);
?ep=<index>&k=<row> opens paused at a row, ?still=WxH gives a bare canvas, ?cam=close the closer camera, ?ghost=0 hides glimpses."""
import base64
import json
import os
import sys

import numpy as np

src, scene_path, out = sys.argv[1:4]
z = np.load(src, allow_pickle=True)
scene = json.load(open(scene_path))
picks = [int(a) for a in sys.argv[4:]] or [int(e) for e in z["featured"]]
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()  # noqa: E731
eps = []
for e in picks:
    s, n = int(z["ep_start"][e]), int(z["ep_len"][e])
    r = slice(s, s + n)
    eps.append({"index": e, "length": n, "outcome": str(z["outcome"][e]), "free_reads": int(z["free_reads"][e]),
                "start_index": int(z["start_index"][e]), "poses": b64(z["poses"][r]), "level": b64(z["level"][r]),
                "water": b64(z["water"][r]),
                "jet": b64(np.concatenate([z["jet_p0"][r], z["jet_v0"][r], z["jet_q"][r, None], z["jet_t"][r, None]], 1)),
                "ghost_tracks": {"beaker": b64(z["ghost_beaker"][r]), "tube": b64(z["ghost_tube"][r])},
                "reads_at": np.nonzero(z["read_landed"][r])[0].tolist(), "contact": (z["contact_n"][r] > 0).astype(int).tolist()})
data = {k: scene[k] for k in ("mesh_q", "camera", "camera_close", "meshes", "vessels", "ghosts", "g")}
data.update({"dt": float(z["dt"]), "mesh_keys": [str(k) for k in z["mesh_keys"]], "episodes": eps})
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_template.html")).read()
assert tpl.count("/*DATA*/null") == 1
open(out, "w").write(tpl.replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c")))
print(f"{out}: episodes {picks}, {os.path.getsize(out) / 1e6:.2f} MB")
