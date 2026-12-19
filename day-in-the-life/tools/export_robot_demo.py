"""Convert a FinrayCubeStack trajectory into the replay file the page plays (web/assets/robot_demo.json).

Two sources:
  python tools/export_robot_demo.py robot_source/stu78/stu78_m6999_poses.npz   # the policy rollout (default)
  python tools/export_robot_demo.py robot_source/demo/episode52.hdf5 web/assets/teleop_demo.json   # the teleop demo

Both store every body's world pose as pos_xyz + quat_xyzw in Newton's Z-up world. The page is Y-up, so
poses are converted with C = a -90 deg rotation about x: (x, y, z) -> (x, z, -y); a quaternion's vector
part transforms the same way and its scalar part is unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "web" / "assets" / "robot_demo.json"
NAMES = ["panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6",
         "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger", "cube_red", "cube_green"]


def zup_to_yup(pose):
    """pos_xyz + quat_xyzw, Newton Z-up -> three.js Y-up."""
    x, y, z, qx, qy, qz, qw = np.moveaxis(pose, -1, 0)
    return np.stack([x, z, -y, qx, qz, -qy, qw], axis=-1)


def from_teleop(path, fps=30):
    import h5py
    f = h5py.File(path, "r")
    meta = dict(f["metadata"].attrs)
    assert meta["pose_convention"] == "pos_xyz + quat_xyzw, world frame", meta["pose_convention"]
    frame_dt = float(meta["dt"]) * int(meta["substeps"])
    step = round(1 / (fps * frame_dt))  # 300 Hz -> 30 Hz
    # body_q order (verified against the URDF offsets and gripper readings): depth-first over the URDF
    # tree (fingers each followed by their tip), then fingertip_centered, the table and the cubes.
    index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16]
    body_q = f["observations/body_q"][::step][:, index]
    grip = f["observations/gripper_targets"][::step, 0]  # the operator's command: 1 = open, 0 = close
    return body_q, 1 / (step * frame_dt), f"{Path(path).name} (teleop demo, {meta['environment']})", {"grip_command": grip.tolist()}


def from_rollout(path):
    """A video_rollout pose log: one pose per policy step; take the first successful episode."""
    d = np.load(path)
    labels = [str(s).rsplit("/", 1)[-1] for s in d["labels"]]
    rename = {"CubeRed": "cube_red", "CubeGreen": "cube_green"}
    index = [[rename.get(l, l) for l in labels].index(n) for n in NAMES]
    done, success = d["done"], d["success"] > 0.5
    end = int(np.flatnonzero(done & success)[0])  # the env auto-resets inside that step: the pose logged there
    start = int(np.flatnonzero(done[:end])[-1]) + 1 if done[:end].any() else 0  # belongs to the next episode
    return d["body_q"][start:end][:, index], 1 / float(d["step_dt"]), f"{Path(path).name} steps {start}-{end - 1} (stu78 policy rollout)", {}


def main(path, out_path=OUT):
    body_q, fps, source, extra = from_teleop(path) if path.endswith(".hdf5") else from_rollout(path)
    poses = zup_to_yup(body_q)
    out = {"source": source, "fps": fps, "bodies": NAMES, "frames": len(poses),
           "poses": np.round(poses, 5).reshape(len(poses), -1).tolist(), **extra}  # poses: [frame][body * 7]
    out_path = Path(out_path)
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{source}: {out['frames']} frames at {fps:.0f} Hz ({out['frames'] / fps:.2f} s), "
          f"{len(NAMES)} bodies, {out_path.stat().st_size / 1024:.0f} KB -> {out_path.name}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["robot_source/stu78/stu78_m6999_poses.npz"]))
