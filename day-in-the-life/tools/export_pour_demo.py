"""Convert the featured pour episode into the replay file the page plays (web/assets/pour_demo.json).

  python tools/export_pour_demo.py   # robot_source/pour/pour_rollouts.npz, episode 10 (start 10, f = 0)

Source: robot_source/pour (see its README): row k = the state after k policy steps (dt 0.05 s), row 0 = the reset,
the last row = the state the success was detected in. Env frame, Z-up, metres, quaternions xyzw. The page is
Y-up, so poses go through export_robot_demo.zup_to_yup, and the jet's points and velocities through the same
axis map, (x, y, z) -> (x, z, -y).

Water (README section 6), per frame:
  water_ml[i]  mL in vessels[i] (beaker, tube); the page hides a vessel's water below 0.05 mL
  level[i]     free-surface height [m] above vessels[i]'s body origin, along world up (+y here)
  jet_t        flight time [s]; 0 = no jet (then jet_p0, jet_v0, jet_r are 0 too)
  jet_p0       release point [m], jet_v0 its velocity [m/s]: p(t) = p0 + v0 t - g t^2 / 2 y, t in [0, jet_t]
  jet_r        tube radius [m] = sqrt(jet_q / (pi |v0|)) clamped to 1.2..5 mm (jet_q is the flow in m^3/s)
Constants: g, and each vessel's bore: a cylinder of radius r from z0 to z1 along the vessel's own axis (its
node's local +y in the Y-up GLB).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_robot_demo import zup_to_yup  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "robot_source" / "pour"
OUT = ROOT / "web" / "assets" / "pour_demo.json"
EPISODE = 10
VESSELS = ["beaker", "tube"]  # the order of the npz's water / level columns


def axis_map(v):
    """A point or vector, Z-up -> Y-up: (x, y, z) -> (x, z, -y)."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def episode(z, e=EPISODE):
    s = int(z["ep_start"][e])
    return slice(s, s + int(z["ep_len"][e]))


def main(out_path=OUT):
    z = np.load(SRC / "pour_rollouts.npz")
    scene = json.loads((SRC / "scene_meshes.json").read_text())
    r = episode(z)
    names = [str(b) for b in z["body_names"]]
    poses = zup_to_yup(z["poses"][r].astype(np.float64))

    on = (z["jet_q"][r] > 0) & (z["jet_t"][r] > 0)  # outside the pour, p0 and v0 hold stale values: zeroed
    v0 = z["jet_v0"][r].astype(np.float64)
    speed = np.maximum(np.linalg.norm(v0, axis=1), 1e-3)
    radius = np.clip(np.sqrt(z["jet_q"][r] / (np.pi * speed)), 0.0012, 0.005)

    rnd = lambda a: (np.round(np.asarray(a, np.float64), 5) + 0.0).tolist()  # + 0.0: no "-0.0" in the file  # noqa: E731
    out = {
        "source": f"pour_rollouts.npz episode {EPISODE} ({z['source'][EPISODE]}, start {z['start_index'][EPISODE]}, "
                  f"f = {z['free_reads'][EPISODE]}; policy NR664)",
        "fps": 1 / float(z["dt"]), "bodies": names, "frames": len(poses),
        "poses": rnd(poses.reshape(len(poses), -1)),  # [frame][body * 7], Y-up
        "g": scene["g"],
        "vessels": [dict(body=k, **scene["vessels"][k]) for k in VESSELS],  # bore: r, z0, z1 [m]
        "water_ml": rnd(z["water"][r][:, :2]),
        "level": rnd(z["level"][r]),
        "jet_t": rnd(np.where(on, z["jet_t"][r], 0)),
        "jet_p0": rnd(np.where(on[:, None], axis_map(z["jet_p0"][r].astype(np.float64)), 0)),
        "jet_v0": rnd(np.where(on[:, None], axis_map(v0), 0)),
        "jet_r": rnd(np.where(on, radius, 0)),
    }
    out_path = Path(out_path)
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{out['source']}: {out['frames']} frames at {out['fps']:.0f} Hz ({(out['frames'] - 1) / out['fps']:.2f} s), "
          f"{len(names)} bodies, jet on {on.sum()} frames ({np.flatnonzero(on)[0] / out['fps']:.2f}-"
          f"{np.flatnonzero(on)[-1] / out['fps']:.2f} s), {out_path.stat().st_size / 1024:.0f} KB -> {out_path.name}")


if __name__ == "__main__":
    main(*sys.argv[1:])
