"""Convert a FinrayCubeStack trajectory into the replay file the page plays (web/assets/robot_demo.json).

Sources:
  python tools/export_robot_demo.py robot_source/cube_press_b16/cube_press_b16_N484.npz   # the press policy (default)
  python tools/export_robot_demo.py robot_source/stu78/stu78_m6999_poses.npz   # the stu78 policy rollout
  python tools/export_robot_demo.py robot_source/demo/episode52.hdf5 web/assets/teleop_demo.json   # the teleop demo

All store every body's world pose as pos_xyz + quat_xyzw in a Z-up world. The page is Y-up, so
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


# The press policy's sim (Isaac Lab, FinrayCubeStack "aftersysid") mounts each Fin Ray finger 3.351 mm further
# out along the finger's y axis than robot.glb's ENPIRE mount (measured from the two mesh sets in their body
# frames; every other link agrees to 0.1 mm). Moving the finger bodies outward puts robot.glb's pads where
# that sim's pads were.
PRESS_FINGER_SHIFT = {"panda_leftfinger": 0.003351, "panda_rightfinger": -0.003351}


def from_cube_press(path, episode=103):
    """The B=16 press policy's eval (robot_source/cube_press_b16): one featured episode, one row per policy
    step (20 Hz), row k = the state before step k's action; the last row is already stacked."""
    d = np.load(path)
    names = [{"red_cube": "cube_red", "green_cube": "cube_green"}.get(str(n), str(n)) for n in d["body_names"]]
    start, length = int(d["ep_start"][episode]), int(d["ep_len"][episode])
    body_q = d["poses"][start:start + length][:, [names.index(n) for n in NAMES]].astype(np.float64)
    for name, shift in PRESS_FINGER_SHIFT.items():
        b = NAMES.index(name)
        x, y, z, w = np.moveaxis(body_q[:, b, 3:], -1, 0)
        finger_y = np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], axis=-1)
        body_q[:, b, :3] += shift * finger_y
    # The part worth watching: the red cube's transit, from first moving 3 cm until it rests on the green one.
    red, green = body_q[:, NAMES.index("cube_red"), :3], body_q[:, NAMES.index("cube_green"), :3]
    moved = np.flatnonzero(np.linalg.norm(red - red[0], axis=1) > 0.03)[0]
    stacked = np.flatnonzero(np.linalg.norm(red - green - [0, 0, 0.04], axis=1) < 0.01)[0]
    dt = float(d["dt"])
    return body_q, 1 / dt, f"{Path(path).name} episode {episode} ({d['outcome'][episode]}, {d['strategy'][episode]})", {
        "transit": [round(moved * dt, 3), round(stacked * dt, 3)]}


def main(path, out_path=OUT):
    body_q, fps, source, extra = (from_teleop(path) if path.endswith(".hdf5")
                                  else from_cube_press(path) if "cube_press" in path else from_rollout(path))
    poses = zup_to_yup(body_q)
    out = {"source": source, "fps": fps, "bodies": NAMES, "frames": len(poses),
           "poses": np.round(poses, 5).reshape(len(poses), -1).tolist(), **extra}  # poses: [frame][body * 7]
    out_path = Path(out_path)
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{source}: {out['frames']} frames at {fps:.0f} Hz ({out['frames'] / fps:.2f} s), "
          f"{len(NAMES)} bodies, {out_path.stat().st_size / 1024:.0f} KB -> {out_path.name}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["robot_source/cube_press_b16/cube_press_b16_N484.npz"]))
