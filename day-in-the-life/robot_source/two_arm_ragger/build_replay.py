"""build_replay.py <export.npz> <scene.json> <out.html> [episode ...] [--tail N]: a self-contained three.js replay (replay_template.html)
of the given episodes (default: the export's featured one), each followed by the first N rows of the next episode (default 90 = 1.5 s)
so the reset is visible. Opens from file:// (no fetch); ?ep=<index>&k=<row> opens paused at a row, &still=WxH gives a bare canvas."""
import base64
import json
import os
import sys

import numpy as np

args = sys.argv[1:]
tail = 90
if "--tail" in args:
    i = args.index("--tail"); tail = int(args[i + 1]); del args[i:i + 2]
src, scene_path, out = args[:3]
z = np.load(src, allow_pickle=True)
scene = json.load(open(scene_path))
picks = [int(a) for a in args[3:]] or [int(e) for e in z["featured"]]
eps = []
for e in picks:
    s, n = int(z["ep_start"][e]), int(z["ep_len"][e])
    m = min(n + tail, len(z["done"]) - s)
    eps.append({"index": e, "length": m, "length_ep": n, "n_success": int(z["ep_successes"][e]),
                "successes": z["successes"][s:s + m].tolist(), "done": z["done"][s:s + m].astype(int).tolist(),
                "poses": base64.b64encode(np.ascontiguousarray(z["poses"][s:s + m], dtype="<f4").tobytes()).decode()})
cam = scene["camera"]
data = {"dt": float(z["dt"]), "tol": round(float(z["success_tolerance"][0]), 6), "mesh_q": scene["mesh_q"], "camera": cam,
        "meshes": scene["meshes"], "mesh_keys": [str(k) for k in z["mesh_keys"]], "episodes": eps}
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_template.html")).read()
assert tpl.count("/*DATA*/null") == 1
open(out, "w").write(tpl.replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c")))
print(f"{out}: episodes {picks}, {os.path.getsize(out) / 1e6:.2f} MB")
