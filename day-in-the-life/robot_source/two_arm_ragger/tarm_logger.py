"""Record one AllegroKuka two-arm reorientation test rollout for the website replay, without editing the code tree.
usage: python tarm_logger.py <out_dir> <isaacgymenvs/train.py hydra overrides ...>   (cwd = the code tree; test=True)
rl_games' player calls task.update_rigid_body_state_dict(tracker) once after env_reset and after every env step, and pickles
the tracker to <checkpoint>.rigid_body_state.pkl when it finishes. This replaces that method (the tree's version stores Euler
angles for a 55-body Blender subset of the last env) with one that stores, for env 0, every rigid body's pose
[x y z qx qy qz qw] (IsaacGym order, env frame), the step bookkeeping, and one camera image written to <out_dir>/frames/."""
import os
import runpy
import sys

import isaacgym  # noqa: F401  (must precede torch)
from isaacgym import gymapi

OUT = os.path.abspath(sys.argv.pop(1))
CAM_W, CAM_H, CAM_HFOV = 1280, 960, 60.0
CAM_POS, CAM_TARGET = (0.0, -2.6, 1.6), (0.0, 0.0, 0.6)

from isaacgymenvs.tasks.allegro_kuka.allegro_kuka_two_arms_reorientation import AllegroKukaTwoArmsReorientation as Task

_create_envs = Task._create_envs


def create_envs_with_camera(self, num_envs, spacing, num_per_row):
    _create_envs(self, num_envs, spacing, num_per_row)
    self._web_cam = None
    if self.graphics_device_id >= 0:
        props = gymapi.CameraProperties()
        props.width, props.height, props.horizontal_fov = CAM_W, CAM_H, CAM_HFOV
        self._web_cam = self.gym.create_camera_sensor(self.envs[0], props)
        self.gym.set_camera_location(self._web_cam, self.envs[0], gymapi.Vec3(*CAM_POS), gymapi.Vec3(*CAM_TARGET))
    print(f"[tarm_logger] camera: {'on' if self._web_cam is not None else 'off (no graphics device)'}", flush=True)


def meta(self):
    env = self.envs[0]
    names = [None] * self.rigid_body_states.shape[1]
    for a in range(self.gym.get_actor_count(env)):
        h = self.gym.get_actor_handle(env, a)
        actor = self.gym.get_actor_name(env, h)
        for b in self.gym.get_actor_rigid_body_names(env, h):
            names[self.gym.find_actor_rigid_body_index(env, h, b, gymapi.DOMAIN_ENV)] = f"{actor}/{b}"
    o = self.gym.get_env_origin(env)
    return dict(body_names=names, env_origin=[o.x, o.y, o.z], dt=float(self.dt * self.control_freq_inv),
                sim_dt=float(self.dt), control_freq_inv=int(self.control_freq_inv),
                object_asset_file=os.path.basename(self.object_asset_files[0]),
                object_scale=[float(s) for s in self.object_asset_scales[0]], object_base_size=float(self.object_base_size),
                arm_root_states=self.root_state_tensor[self.arm_indices[0], 0:7].cpu().numpy().tolist(),
                max_episode_length=int(self.max_episode_length), max_consecutive_successes=int(self.max_consecutive_successes),
                camera=dict(pos=list(CAM_POS), target=list(CAM_TARGET), hfov_deg=CAM_HFOV, width=CAM_W, height=CAM_H)
                if self._web_cam is not None else None)


def record(self, d, env_idx=-1):
    e = 0
    if "meta" not in d:
        d["meta"].append(meta(self))
    d["poses"].append(self.rigid_body_states[e, :, 0:7].cpu().numpy().copy())
    d["goal"].append(self.goal_states[e, 0:7].cpu().numpy().copy())
    d["dof_pos"].append(self.arm_hand_dof_pos[e].cpu().numpy().copy())
    d["done"].append(int(self.reset_buf[e]))
    d["goal_reset"].append(int(self.reset_goal_buf[e]))
    d["progress"].append(int(self.progress_buf[e]))
    d["successes"].append(float(self.successes[e]))
    d["tol"].append(float(self.success_tolerance))
    d["control_steps"].append(int(self.control_steps))
    if self._web_cam is not None:
        self.gym.fetch_results(self.sim, True)
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        k = len(d["poses"]) - 1
        self.gym.write_camera_image_to_file(self.sim, self.envs[0], self._web_cam, gymapi.IMAGE_COLOR,
                                            os.path.join(OUT, "frames", f"{k:06d}.png"))


import isaacgymenvs, rl_games
print(f"[tarm_logger] isaacgymenvs from {os.path.dirname(isaacgymenvs.__file__)}, rl_games from {os.path.dirname(rl_games.__file__)}", flush=True)
Task._create_envs = create_envs_with_camera
Task.update_rigid_body_state_dict = record
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
train_py = os.path.abspath("isaacgymenvs/train.py")
sys.argv[0] = train_py
runpy.run_path(train_py, run_name="__main__")
