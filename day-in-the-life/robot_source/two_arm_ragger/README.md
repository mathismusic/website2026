# Two-arm reorientation, RAgger (paper run, seed 0): 3D replay data

Location: `acadia:/home/krishna/Documents/sim2real/website_rollouts/two_arm_ragger/` (user `krishna`). Prepared 2026-12-20.

## 1. What the data is

- **Sim.** Isaac Gym (PhysX, GPU pipeline), task `AllegroKukaTwoArmsLSTM`, subtask reorientation.
  - Code: the SAPG/IsaacGymEnvs tree the policy was trained with (`sapg_paper_prevbuf` at 33e3b3e), used unmodified. A wrapper (`tarm_logger.py`) replaced the task's logging method and wrapped its environment construction to add the camera.
  - Scene: two KUKA iiwa7 arms, each carrying an Allegro hand with touch-sensor fingertips. They face each other across a table.
- **Task.** Bring the object to a sequence of target poses (position and orientation). The goal is drawn as a second copy of the object.
  - A target counts as reached when the largest distance between the object's 4 keypoints and the goal's is ≤ tolerance × 1.5. The keypoints are 4 corners of a box 1.5× the object's size.
  - Here the tolerance is 0.01, the curriculum's floor, so the threshold is 1.5 cm.
  - After each success a new target is drawn: random orientation, position near one of the two hands (x ≈ ±0.75 m), side chosen at random.
- **Policy.** PPO + RAgger, the paper's two-arm run `00_paperPREVBUFtarm_s0_24576envs_prevbuf8u_1p_paper`, epoch 60,000 (its last checkpoint).
  - Its training log ends at 44.9 successes per episode (101-epoch mean 44.86), at tolerance 0.01.
  - It is the run behind the paper's `two_arms_PPORAgger_tarm_s0_10succ.mp4`.
- **Eval.** 1 env, seed 0, deterministic (mean) actions, 4 consecutive episodes, run on an NVIDIA A40.

| Episode | Rows | Length | Successes | How it ended | Targets that switched sides |
|---|---|---|---|---|---|
| 0 | 1,845 | 30.8 s | 35 | the no-success timeout (599 steps after its last success), on target 36, with the object 5 mm from the goal position and still in hand | 17 (of 36 targets) |
| 1 | 1,792 | 29.9 s | 50 | the 50-success cap | 29 (of 50) |
| **2 (featured)** | 1,763 | 29.4 s | 50 | the 50-success cap | 30 (of 50) |
| 3 | 1,673 | 27.9 s | 50 | the 50-success cap | 30 (of 50) |

  - In the 50-success episodes a target takes 33.5–35.8 rows (≈ 0.6 s) on average.
  - The object's x changes sign 30 / 31 / 32 times in episodes 1–3. Nearly all of these are passes from one hand to the other.
    - A few are the object dithering near x = 0; with a ±0.1 m band, episode 3 drops to 30.
    - Episode 2's 31 holds even with a ±0.2 m band.
    - Contacts are not logged, so a pass is inferred from the motion.
  - The player's own printout says "successes: 33.75". That counter reports each episode's predecessor (0, 35, 50, 50). The per-episode counts above come from the task's counter on each done row.
- **State, not render.** Every pose is the physics state (`rigid_body_states`), read after each 60 Hz control step. Nothing comes from images.

## 2. Files

| File | What it is |
|---|---|
| `two_arm_ragger_s0_ep60000.npz` | all 4 episodes: every rigid body's pose per row, plus labels (fields below) |
| `scene_meshes.json` | visual meshes, each in its body's frame (Section 5) |
| `replay_featured.html` | reference replay of episode 2 plus the first 1.5 s of episode 3 (so the reset is visible). Open in a browser (orbit, scrub, play); three.js loads from cdn.jsdelivr.net |
| `replay_template.html`, `build_replay.py` | the replay's source: `python build_replay.py two_arm_ragger_s0_ep60000.npz scene_meshes.json out.html [episode ...] [--tail N]` |
| `sim_video_featured.mp4` | **the sim's own camera, same run, same episode**: episode 2 plus the same 90-row tail, 60 fps, 1,853 frames. Frame k = replay row k |
| `sim_video_all.mp4` | the sim camera for all 7,073 rows (4 episodes back to back), 60 fps |
| `check_vs_sim_video.py`, `check_vs_sim_video.png`, `check_sim_frames/` | the check that the replay reproduces the sim camera (Section 7). `check_sim_frames/` holds the 4 raw sim images it uses: `python check_vs_sim_video.py two_arm_ragger_s0_ep60000.npz replay_featured.html check_sim_frames 2 <out_dir> 30 881 1242 1762` |
| `tarm_logger.py`, `run_tarm.sh` | how the rollout was recorded (Isaac Gym test mode, `test=True num_envs=1`, the trained checkpoint) |
| `export_tarm_rollout.py`, `build_scene_meshes.py` | logger pickle → npz; URDF → `scene_meshes.json` |

`two_arm_ragger_s0_ep60000.npz` fields:

| Key | Shape, type | Meaning |
|---|---|---|
| `poses` | (7073, 51, 7) float32 | per row and body: `[x, y, z, qx, qy, qz, qw]` |
| `body_names` | (51,) | `<actor>/<body>` in Isaac Gym's order (Section 3); the order of `poses` axis 1 |
| `mesh_keys` | (51,) | the matching `scene_meshes.json` body key: the same names, with the table's entry blank (`""`) because the table is drawn under `static` |
| `ep_start`, `ep_len` | (4,) int | episode e = rows `ep_start[e] … ep_start[e] + ep_len[e] − 1`; its last row is its done row |
| `ep_successes`, `ep_complete` | (4,) | successes per episode; all 4 episodes end with a done row |
| `featured` | (1,) int | 2: the shortest 50-success episode that has another episode after it |
| `done` | (7073,) bool | the step that ended an episode (one per episode, on its last row) |
| `goal_reset` | (7073,) bool | a success on this row; the goal moves to the next target on the next row |
| `successes` | (7073,) int16 | successes so far in the episode (including this row's) |
| `progress` | (7073,) int16 | steps since the reset or the last success, whichever was later (0 on a success row). The episode ends when it reaches 599 (the code tests `progress ≥ episodeLength − 1`, episodeLength = 600) |
| `success_tolerance` | (7073,) float32 | 0.01 on every row |
| `goal` | (7073, 7) float32 | the current target pose `[x y z qx qy qz qw]`; equal to the `goal_object/object` body pose up to float32 rounding (≤ 1.2e-7) |
| `dof_pos` | (7073, 46) float32 | joint angles [rad], arm0 then arm1. Per arm: iiwa7 joints 1–7, then index, middle, ring and thumb joints 0–3 (23 per arm). Optional: `poses` already holds every body |
| `raw_index` | (7073,) int | the logger record each row came from = the sim camera frame number (Section 3) |
| `dt` | float | 0.01667 s per row (60 Hz) |
| `object_asset`, `object_scale`, `object_base_size` | | `032_cube_400_75_100.urdf`, (4.0, 0.75, 1.0), 0.05 m: the object is 0.200 × 0.0375 × 0.050 m |
| `table_pose`, `arm_root_states`, `env_origin` | | the fixed poses (Section 4); env origin (0, 0, 0) |
| `camera` | str (JSON) | the sim camera used for the video (Section 4), as JSON text; `scene_meshes.json` has the same camera |

## 3. Conventions

- **Frame.** The env frame. With one env, its origin is the world origin (0, 0, 0). **Z is up**; units are metres.
  - Checked in the data: the table body is at (0, 0, 0.38) on every row.
  - Checked in the data: the arm bases are at (−1.1, 0, 0) and (+1.1, 0, 0), rotated +90° and −90° about z, on every row.
- **Quaternions.** `[qx, qy, qz, qw]`, scalar **last** (Isaac Gym's order). Unit quaternions (norms within 2.4e-7 of 1) that rotate the body frame into the env frame.
  - three.js `quaternion.set(x, y, z, w)` takes them as they are.
  - Each pose is the body's link frame, not its centre of mass. This is confirmed by forward kinematics: on every row, the URDF chain driven by `dof_pos` reproduces all 48 arm/hand body poses to within 2.1e-6 m.
- **Bodies (51).** Actors in order: `arm0` (24 bodies), `arm1` (24), `object`, `table_object`, `goal_object`.
  - The sim loads the URDF with `collapse_fixed_joints=True`, so links joined by fixed joints are not bodies of their own:
    - `iiwa7_link_0` is merged into `iiwa7_base_link`;
    - `iiwa7_link_ee`, `allegro_mount` and the palm (`palm_link`) are merged into `iiwa7_link_7`.
  - A merged body keeps its parent's frame. `scene_meshes.json` already puts the merged links' visuals on those bodies.
  - Per arm the bodies are `iiwa7_base_link`, `iiwa7_link_1 … 7`, then `{index, middle, ring, thumb}_link_0 … 3`. Each `*_link_3` is a fingertip with a touch sensor.
- **Time and resets.** Taken from the code order and checked in the data.
  - **Row k of an episode is the state (k + 1)·dt after the episode's reset.** The reset state itself is not logged, so an episode's first row is already one step in. The replay's clock shows (k + 1)·dt.
  - **An episode's last row is its done row** (`done` = 1, the step that ended it). It still shows the old episode, because the reset is applied at the start of the next step.
  - The next row is the new episode's first row. Expect a jump there: the object teleports to its new start pose and the arms to their reset pose.
  - The first action of each later episode is computed from the previous episode's final observation, with the LSTM state zeroed. This is how the IsaacGymEnvs player works.
  - Two kinds of logger record have been removed:
    - the record taken before the first step (pre-reset);
    - the player's no-op `env_reset` record between episodes, which repeated the done row.
    - `raw_index` keeps the mapping back to the logger records.
  - **Goal changes lag one row in the same way.** On a success row (`goal_reset` = 1) the goal still shows the target just reached. The new target appears on the next row.
- **Episode end.** An episode ends at 50 successes (the cap), when `progress` reaches 599 (599 steps without a success; the counter restarts at every success), or if the object falls below z = 0.1.
- **Not the cube package's timing.** In the cube package, row k is the state at k·dt, before that step's action, and the end is detected after the last row. Here row k is (k + 1)·dt after the reset, and the last row is the done step itself. A player shared between the two packages needs a per-package offset.
- **Random pushes.** During this test, random forces act on the object as they did in training: scale 2.0, with a per-step probability between 0.001 and 0.1. A sudden small jerk of the object in the replay is one of these pushes, not a data error.

## 4. Fixed vs per step

| | Value |
|---|---|
| Table (fixed) | box 1.1 × 0.4 × 0.3 m centred at (0, 0, 0.38): x −0.55…0.55, y −0.2…0.2, z 0.23…0.53 (**top at z = 0.53**). Its URDF has no material, so the sim draws it white |
| Ground | the sim's ground plane at z = 0 (the checkerboard in the sim video); not in `scene_meshes.json` |
| Arm bases | (∓1.1, 0, 0), ±90° about z (also in `poses`) |
| Object | the stick above, 0.200 × 0.0375 × 0.050 m, centred on its pose, faces coloured red / green / blue / yellow / cyan / white. It is fixed for env 0 (the task's seeded asset shuffle), not drawn per episode |
| Goal | the same asset and size as the object. A visual copy with no collisions, drawn **opaque and identical to the object** in the sim. Its pose is in `poses` and in `goal`. You may want to make it translucent on the website |
| Camera (the sim video's) | position (0, −2.6, 1.6), target (0, 0, 0.6), up +z, **horizontal** FOV 60°, 1280 × 960 (4:3) |
| Per step, all in `poses` | the 48 arm/hand bodies, the object, the goal. The object's start pose and every target are drawn at random; all of them are captured in `poses` |

## 5. Meshes: `scene_meshes.json`

Same encoding as the cube package:
- `meshes` is a list of `{body, color, mesh: {p, i, nv, nf}}`.
- `p` is base64 of little-endian **int16** xyz; each vertex is int16 × `mesh_q` (5e-5 m).
- `i` is base64 of little-endian **uint32** triangle indices, wound counter-clockwise seen from outside (three.js FrontSide).
- **Each mesh is already in its body's frame**: apply the body's pose and nothing else.
- Body keys are the npz `body_names`, plus `static` for the table, which is already in the env frame (draw it at the identity).
- One body can own several entries. For example, `iiwa7_link_7` has the wrist, the mount and the palm, and the object has one entry per face colour.
- `camera` is the sim camera.

Where the meshes come from:
- **Arms and hands:** the visual meshes of the URDF the sim loaded (`kuka_allegro_touch_sensor.urdf`).
  - Placed through the URDF's fixed-joint and visual origins into the surviving body's frame.
  - Decimated by 1.5 mm vertex clustering: 175k faces from 369k.
  - Colours are the URDF materials: orange links, dark-grey hand, green fingertip sensors. This is what the sim camera shows.
  - The exception is `allegro_mount`, whose material (`color_j7`) is not defined in the URDF; it is drawn mid-grey (0.6).
- **Object and goal:** the unit cube `cube_multicolor.obj`, scaled per axis to 0.200 × 0.0375 × 0.050 m.
- **Table:** a box with unshared vertices, so computed normals give flat faces.

## 6. Reconstruction recipe

As in the cube package's README, Section 6: one group per body key, poses applied as `position.set(x, y, z)` and `quaternion.set(qx, qy, qz, qw)`. Then:
- Skip `mesh_keys` entries that are blank (the table).
- Use `camera.up = (0, 0, 1)`, and convert the horizontal FOV to three.js's vertical one: `vfov = 2·atan(tan(hfov/2)/aspect)`.
- For a y-up scene, put everything under a root group with `rotation.x = −π/2`.
  - Either put the camera under that root too, or convert it: position (0, 1.6, 2.6), target (0, 0.6, 0), up (0, 1, 0).
- `replay_template.html` uses three.js r128 from the CDN (`examples/js` OrbitControls). On r155+ use the module import, and expect lighting and colours to shift.
- Rows are 16.7 ms apart. Playing every row at 60 fps is real time.

## 7. Checked against the sim's own camera

- **Setup.** The sim camera images come from the same run, written in the same logger call as each pose record. So row r of episode 2 pairs exactly with raw sim frame `raw_index[ep_start[2] + r]` (e.g. r = 30 → 3670), which is frame r of `sim_video_featured.mp4`.
  - I rendered `replay_featured.html` headless (Chrome, software WebGL) at 1280 × 960 with the camera above.
  - I compared silhouettes picked by hue: the orange arm links, and the red and blue faces of the object and goal.
  - Hue is used because the sim's shading and shadows defeat fixed RGB thresholds.

| Row in episode 2 | Replay row | Orange links: centroid error, IoU | Object + goal: centroid error, IoU |
|---|---|---|---|
| 30 | 30 | 0.1 px, 0.990 | 0.2 px, 0.946 |
| 30 | 27 / 33 (wrong rows) | 7.3 / 14.9 px, 0.615 / 0.712 | 4.7 / 0.2 px, 0.929 / 0.945 (not discriminating: the static goal's blue face dominates this mask here) |
| 881 (mid-episode) | 881 | 3.2 px, 0.983 | 0.6 px, 0.899 |
| 881 | 878 / 884 | 21.5 / 12.3 px, 0.797 / 0.815 | 17.3 / 12.4 px, 0.303 / 0.000 |
| 1242 (the object moving fast, 1 row before its fastest step) | 1242 | 0.6 px, 0.990 | no red/blue face in view |
| 1242 | 1239 / 1245 | 14.8 / 12.7 px, 0.577 / 0.600 | |
| 1762 (done row) | 1762 | 3.0 px, 0.977 | 1.2 px, 0.849 |
| 1762 | 1759 | 12.6 px, 0.733 | 12.0 px, 0.343 |

- IoU is the overlap of the two silhouettes; 1 means identical.
- `check_vs_sim_video.png` stacks rows 30, 881 and 1762 top to bottom, each as sim frame | replay | 50 % blend. The arms, hands, stick and table edges coincide, with single outlines in the blend; only the lighting differs, and the sim has a ground plane and shadows.
- Video encoding check: frame 881 of `sim_video_featured.mp4` is the closest of frames 880–882 to the raw sim image for row 881 (mean |diff| 1.09 vs 1.66 and 1.69).

## 8. Caption

> Two robot arms with dexterous hands work together to turn a 20 cm stick into one target pose after another, matching each to within 1.5 cm. Targets jump between the two sides, so the arms keep passing the stick from hand to hand: 50 targets in 29 s, with 31 passes. The policy is PPO trained with RAgger, from our paper.

## 9. Provenance and caveats

- **Checkpoint.** `last_00_paperPREVBUFtarm_s0_…_ep_60000_rew__55147.6_.pth` (md5 d85d621b), copied from the training run's directory.
- **Code and environment.**
  - The trained model, its input normaliser and the curriculum tolerance load from the checkpoint. The tolerance is the 0.01 floor on every row.
  - The test ran in our cluster's Isaac Gym environment (PyTorch 2.4.1) on an A40. Training used another Python environment on L40S GPUs.
  - GPU PhysX is not bit-reproducible across hardware. A second, camera-less run of the same command on an L40S gave a different but statistically similar rollout: 4 episodes, all at the 50-success cap.
- **What is not in the data.**
  - Contact forces and the random pushes themselves (their effect is in the poses).
  - The policy's actions.
  - The ground plane.
