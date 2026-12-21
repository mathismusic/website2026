"""build_replay.py <export.npz> <scene.json> <out.html> [episode ...]: a self-contained three.js replay (replay_template.html) of
the given episodes (default: the export's featured ones). Opens from file:// (no fetch); ?ep=<index>&k=<row> opens paused at a row."""
import base64
import json
import os
import sys

import numpy as np

src, scene_path, out = sys.argv[1:4]
z = np.load(src, allow_pickle=True)
scene = json.load(open(scene_path))
picks = [int(a) for a in sys.argv[4:]] or [int(e) for e in z["featured"]]
eps = []
for e in picks:
    s, n = int(z["ep_start"][e]), int(z["ep_len"][e])
    eps.append({"index": e, "length": n, "outcome": str(z["outcome"][e]), "strategy": str(z["strategy"][e]),
                "reads_left": z["reads_left"][s:s + n].tolist(),
                "poses": base64.b64encode(np.ascontiguousarray(z["poses"][s:s + n], dtype="<f4").tobytes()).decode()})
data = {"dt": float(z["dt"]), "mesh_q": scene["mesh_q"], "camera": scene["camera"], "meshes": scene["meshes"],
        "mesh_keys": [str(k) for k in z["mesh_keys"]], "episodes": eps}
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_template.html")).read()
assert tpl.count("/*DATA*/null") == 1
open(out, "w").write(tpl.replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c")))
print(f"{out}: episodes {picks}, {os.path.getsize(out) / 1e6:.2f} MB")
