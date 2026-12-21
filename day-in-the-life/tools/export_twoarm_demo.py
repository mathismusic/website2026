"""Convert the featured two-arm episode into the replay file the page plays (web/assets/twoarm_demo.json).

  python tools/export_twoarm_demo.py   # robot_source/two_arm_ragger/two_arm_ragger_s0_ep60000.npz, episode 2

Source: robot_source/two_arm_ragger (see its README): two KUKA iiwa7 arms with Allegro hands pass a 20 cm stick
between them to reach 50 target poses (PPO + RAgger, Isaac Gym). Row k of an episode is the state (k + 1) * dt after
its reset (dt = 1/60 s); the last row is the done row. Env frame = world, Z-up, metres, quaternions xyzw.

The replay keeps every 2nd row (30 Hz): frame f = row 2f. The page is Y-up, so poses go through
export_robot_demo.zup_to_yup. Body names "<actor>/<body>" become node names "<actor>__<body>" (three.js strips "/"
from node names); blender/scene_twoarm.py names the GLB nodes the same way. All 51 bodies are replayed, the table
(constant pose) included.

Extra fields, per frame: successes (targets reached so far). passes: the frames where the stick's x changes sign
(the first frame on the new side); in this episode every one is a toss from one hand to the other.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_robot_demo import zup_to_yup  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "robot_source" / "two_arm_ragger"
OUT = ROOT / "web" / "assets" / "twoarm_demo.json"
EPISODE = 2  # the npz's `featured` episode: 50 successes in 29.4 s
STEP = 2  # 60 Hz rows -> 30 Hz frames


def node_name(body):
    """npz body name -> GLB node name: 'arm0/iiwa7_link_7' -> 'arm0__iiwa7_link_7'."""
    return body.replace("/", "__")


def rows(z, e=EPISODE):
    """The episode's rows kept in the replay (every STEP-th, starting at its first row)."""
    s = int(z["ep_start"][e])
    return np.arange(s, s + int(z["ep_len"][e]), STEP)


def main(out_path=OUT):
    z = np.load(SRC / "two_arm_ragger_s0_ep60000.npz")
    assert int(z["featured"][0]) == EPISODE
    r = rows(z)
    names = [str(b) for b in z["body_names"]]
    poses = zup_to_yup(z["poses"][r].astype(np.float64))
    x = z["poses"][r, names.index("object/object"), 0]
    passes = np.flatnonzero((x[1:] > 0) != (x[:-1] > 0)) + 1
    dt = float(z["dt"])

    out = {
        "source": f"two_arm_ragger_s0_ep60000.npz episode {EPISODE} (its rows 0-{r[-1] - r[0]} = npz rows {r[0]}-{r[-1]}, "
                  f"every {STEP}nd; "
                  f"{int(z['ep_successes'][EPISODE])} successes; AllegroKuka two-arm reorientation, PPO + RAgger)",
        "fps": 1 / (STEP * dt), "bodies": [node_name(b) for b in names], "frames": len(r),
        "poses": (np.round(poses, 5) + 0.0).reshape(len(r), -1).tolist(),  # [frame][body * 7], Y-up; + 0.0: no "-0.0"
        "successes": z["successes"][r].astype(int).tolist(),
        "passes": passes.tolist(),
    }
    out_path = Path(out_path)
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{out['source']}: {out['frames']} frames at {out['fps']:.3f} Hz ({(out['frames'] - 1) / out['fps']:.2f} s), "
          f"{len(names)} bodies, successes {out['successes'][0]}->{out['successes'][-1]}, {len(passes)} passes, "
          f"{out_path.stat().st_size / 1e6:.2f} MB -> {out_path.name}")


if __name__ == "__main__":
    main(*sys.argv[1:])
