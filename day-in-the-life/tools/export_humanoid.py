"""Convert the IsaacGym Humanoid pose log into the treadmill replay the page plays (web/assets/humanoid_run.json).

  python tools/export_humanoid.py   # robot_source/humanoid/humanoid_timeA2AB2x2_best_poses.npz

The log holds the 16 MJCF bodies' poses (pos_xyz + quat_xyzw, the sim's Z-up world, one per 1/60 s control
step) over two full episodes. The env applies a reset one step after `done`, so the frame after `done` is one
more physics step from the end state and the next episode starts the frame after that.

Treadmill: the policy sprints ~142 m, so every frame is moved into a frame that follows the run. The root
path is the torso's xy averaged over one gait cycle (which keeps the sway within a stride); it is subtracted,
and each frame is turned by minus the path's heading so the run is along +x. The belt's distance is the root
path's length so far; the page scrolls the belt by it, which is what keeps stance feet moving with the belt.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_robot_demo import zup_to_yup  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "robot_source" / "humanoid" / "humanoid_timeA2AB2x2_best_poses.npz"
OUT = ROOT / "web" / "assets" / "humanoid_run.json"
CYCLE = 24          # gait period in control steps (0.398 s), from the feet's height autocorrelation
START_SPEED = 1.0   # m/s; standing still, the heading is undefined, so it is held until the run gets going


def episode(d):
    """The second episode: from two frames after the first `done` through the second `done`."""
    done = np.flatnonzero(d["done"])
    return d["body_q"][done[0] + 2:done[1] + 1]


def root_path(torso_xy):
    """Centred moving average over one gait cycle (edges padded with the end values)."""
    pad = np.pad(torso_xy, ((CYCLE // 2, CYCLE // 2 - 1), (0, 0)), mode="edge")
    kernel = np.ones(CYCLE) / CYCLE
    return np.stack([np.convolve(pad[:, i], kernel, mode="valid") for i in range(2)], axis=1)


def heading(path, dt):
    v = np.gradient(path, dt, axis=0)
    psi = np.arctan2(v[:, 1], v[:, 0])
    moving = np.flatnonzero(np.linalg.norm(v, axis=1) > START_SPEED)[0]
    psi[:moving] = psi[moving]
    return np.unwrap(psi)


def quat_mul(a, b):
    """Hamilton product of xyzw quaternions."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def treadmill(body_q, dt):
    """Body poses in the frame that follows the run, and the belt distance per frame."""
    path = root_path(body_q[:, 0, :2])
    psi = heading(path, dt)
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    rx, ry = body_q[..., 0] - path[:, None, 0], body_q[..., 1] - path[:, None, 1]
    turn = np.stack([np.zeros_like(psi), np.zeros_like(psi), np.sin(-psi / 2), np.cos(-psi / 2)], axis=-1)
    out = np.concatenate([np.stack([c * rx + s * ry, -s * rx + c * ry, body_q[..., 2]], axis=-1),
                          quat_mul(turn[:, None], body_q[..., 3:7])], axis=-1)
    belt = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return out, belt


def main():
    d = np.load(SRC)
    dt = float(d["step_dt"])
    poses, belt = treadmill(episode(d), dt)
    poses = zup_to_yup(poses)
    out = {"source": f"{SRC.name} episode 2 (IsaacGymEnvs Humanoid, PPO, deterministic)", "fps": 1 / dt,
           "bodies": [str(n) for n in d["labels"]], "frames": len(poses),
           "poses": np.round(poses, 5).reshape(len(poses), -1).tolist(),  # [frame][body * 7]
           "belt": np.round(belt, 4).tolist()}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{out['source']}: {out['frames']} frames at {out['fps']:.2f} Hz ({out['frames'] * dt:.2f} s), "
          f"belt {belt[-1]:.1f} m, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
