# Cube stacking, robust ("press") strategy at B = 16: 3D replay data

Location: `acadia:/home/krishna/Documents/sim2real/website_rollouts/cube_press_b16/` (user `krishna`).
Prepared 2026-12-19.

## 1. What the data is

- **Sim:** Isaac Lab on the PhysX backend (`isaaclab_tasks_experimental_physx`), not Newton.
  - Task: FinrayCubeStack, "aftersysid" budget env (`FinrayCubeStackBudgetConstrainedPhysX`, with `constraintEnabled=false`).
  - Scene: a Franka Panda with Fin Ray fingers, plus a red and a green 4 cm cube on a table. The task is to stack red on green.
- **Policy N484** (FlashSAC, checkpoint `model_126400`). The policy sees the cubes only through *glimpses*: noisy pose reads (`senseNoisePerMeter = 0.05`, corner-fit).
  - It may take B glimpses per episode. This eval uses B = 16; training drew B from {0, 1, 2, 4, 8, 16}.
- **Eval:** 256 cold starts (seed 0) with deterministic (mean) actions.
  - Outcomes: 214 successes (83.6 %) and 42 time-outs.
  - Strategy:
    - **press**: 180 episodes, 163 succeed (91 %);
    - direct lift: 75 episodes, 50 succeed (67 %);
    - never gripped: 1 episode.
- **State, not render:** every pose is the physics state, read from the sim at each 20 Hz control step.
  - Robot: Isaac Lab `body_link_pose_w`.
  - Cubes: `root_link_pose_w`.
  - Nothing comes from images.

## 2. Files

| File | What it is |
|---|---|
| `cube_press_b16_N484.npz` | all 256 episodes: poses of every moving body per step, plus labels (fields below) |
| `scene_meshes.json` | the sim's own visual meshes, each in its body's frame (Section 5) |
| `replay_featured.html` | reference replay of 3 featured press successes; open it in a browser (orbit, scrub, play) |
| `replay_template.html`, `build_replay.py` | the reference replay's source; `python build_replay.py cube_press_b16_N484.npz scene_meshes.json out.html [episode ...]` |
| `export_cube_rollouts.py` | how the npz was made from the sim's step log |
| `check_vs_sim_video.py`, `check_vs_sim_video.png` | the check that this recipe reproduces the sim's own camera (Section 7) |

`cube_press_b16_N484.npz` fields:

| Key | Shape, type | Meaning |
|---|---|---|
| `poses` | (87900, 13, 7) float32 | per row and body: `[x, y, z, qx, qy, qz, qw]` |
| `body_names` | (13,) | `panda_link0 … panda_link7, panda_hand, panda_leftfinger, panda_rightfinger, red_cube, green_cube` (the order of `poses` axis 1) |
| `mesh_keys` | (13,) | the matching `scene_meshes.json` body keys: `robot/panda_link0 …`, `red`, `green` |
| `ep_start`, `ep_len` | (256,) int | episode e = rows `ep_start[e] … ep_start[e] + ep_len[e] − 1` |
| `outcome` | (256,) str | `success` / `time-out` |
| `strategy` | (256,) str | `press` / `direct` / `never gripped` (rule in `export_cube_rollouts.py`) |
| `featured` | (3,) int | 103, 196, 115: the press successes nearest the median press-success length (195 rows) |
| `dt` | float | 0.05 s per row (20 Hz) |
| `reads_left` | (87900,) int16 | glimpses left; a drop from row k to k + 1 means a glimpse was taken |
| `gripper_width` | (87900,) float32 | finger opening [m] (sum of the two finger joints; 0.075 open) |

## 3. Conventions

- **Frame:** the env frame, which is the world frame minus this env's origin.
  - Z is up, units are metres.
  - The robot base (`panda_link0`) sits at the origin with the identity orientation at every step.
- **Quaternions:** `[qx, qy, qz, qw]`, scalar **last**. They are unit quaternions and rotate the body frame into the env frame.
  - three.js `quaternion.set(x, y, z, w)` takes them as they are.
- **Time:** row k of an episode is the state at time k·dt. It is the state the policy acted from at step k, before that step's action.
- **Episode end:** an episode's end is detected *after* the action taken from its last row, at time `ep_len · dt`.
  - The state after that final action is not logged.
  - In every success red already rests on green at the last row: 40.0 mm above it, gripper open at 75 mm, and red moves ≤ 0.03 mm over that row.
  - So holding the last row is accurate.
  - Each env logs only its first episode, before any reset, so no row belongs to a next episode.
- **Precision:** the sim logged the robot links as float16, about 0.5 mm in position. Their quaternions are renormalised to unit length here. The cubes are float32.

## 4. Fixed vs per step

| | Value |
|---|---|
| Table (fixed) | box 1.2 × 1.0 × 0.10 m: x 0.31…1.51, y −0.5…0.5, z 0.035…0.135 (**top at z = 0.135**) |
| White patch (fixed) | a 0.30 × 0.60 × 0.001 m visual plate on the table (`WhiteRegion` prim): x 0.435…0.735, y −0.3…0.3; optional |
| Cubes | edge 0.040 m, centred on their pose; a cube resting on the table has z = 0.155 |
| Robot base | origin, identity |
| Camera (the sim's video camera) | position (1.35, 0, 0.55), target (0.42, 0, 0.12), **horizontal** FOV 52°, 4:3 |
| Per step | the 11 robot link poses, the 2 cube poses (plus `reads_left`, `gripper_width`) |

## 5. Meshes: `scene_meshes.json`

- `meshes` is a list of entries `{body, color, mesh: {p, i, nv, nf}}`.
  - `color` is the material's diffuse RGB in 0–1. The sim camera renders it lighter.
  - `p` is base64 of little-endian **int16** xyz triplets. Each vertex is int16 × `mesh_q`, with `mesh_q` = 5e-5 m.
  - `i` is base64 of little-endian **uint32** triangle indices, `nf` × 3 of them.
- **Each mesh is already in its body's frame, the same frame as that body's pose.** Place it by applying the pose directly, with no extra offset. Body keys:
  - `robot/<link>`;
  - `red`, `green`;
  - `static`: the table and the white patch, already in the env frame, so draw them at the identity.
- One body can own several entries; for example, `robot/panda_hand` has the hand plus a mount box. Put them all under the same node.
- Robot meshes are the sim's own USD visual geometry, decimated by 1.5 mm vertex clustering, with collision shapes excluded. So no URDF is needed.
  - If you use your own URDF/Blender meshes instead: the link frames here are the sim's USD rigid-body frames, and I have not checked that they equal your URDF's link frames.
  - Test one frame against `replay_featured.html` before relying on them.

## 6. Reconstruction recipe (what `replay_template.html` does)

```js
// meshes: one THREE.Group per body key; "static" meshes go straight into the scene (identity)
const p16 = new Int16Array(bytes(m.mesh.p).buffer), pos = Float32Array.from(p16, v => v * scene.mesh_q);
geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
geo.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes(m.mesh.i).buffer), 1));
geo.computeVertexNormals();
// per frame k: body b's node takes poses[k][b]
node.position.set(p[0], p[1], p[2]);
node.quaternion.set(p[3], p[4], p[5], p[6]);       // x, y, z, w
// camera: z up; three.js wants the vertical FOV
camera.up.set(0, 0, 1);
camera.fov = 2 * Math.atan(Math.tan(hfov / 2) / aspect) * 180 / Math.PI;
```

- **Y-up scene:** put everything under one root group with `rotation.x = −π/2`. That maps the data's z-up onto y-up without touching any pose.
- **Smoother playback:** interpolate between rows (50 ms apart), lerping positions and slerping quaternions.

## 7. Verified against the sim's own camera

- **Test setup.** I used N492, a sibling policy on the same task with B = 16, because its rollouts were also rendered by the sim camera. Its log went through the same exporter.
  - I rendered `replay_template.html` headless at 1280 × 960 with the camera above.
  - I compared the result with the sim's video frames (`check_vs_sim_video.py`) using the red and green cube silhouettes. The masks pick pixels where one colour channel dominates.
- **Video alignment.** The sim's video frame k shows the state *after* step k, which is row **k + 1**.

| Video frame | Replay row | Red: centroid error, IoU | Green: centroid error, IoU |
|---|---|---|---|
| 20 (arm moving) | 21 | 0.7 px, 0.970 | 1.4 px, 0.946 |
| 190 (red moving 8.7 mm/step) | 191 | 0.6 px, 0.964 | 1.3 px, 0.937 |
| 190 | 190 (the other alignment) | 13.1 px, 0.644 | 7.2 px, 0.760 |
| 207 (settled stack) | 208 | 0.6 px, 0.968 | 1.3 px, 0.936 |

- IoU is the overlap of the two silhouettes: 1 means identical.
- In `check_vs_sim_video.png` (columns: sim frame | replay | 50 % blend), the arm links, hand, Fin Ray fingers, cubes and table edges coincide, with single outlines in the blend.
- Only the shading differs.

## 8. What makes the press strategy worth watching (caption)

> With only 16 noisy glimpses of where the cubes are, the policy doesn't line the cubes up by sight. It slides the red cube along the table into the green cube's side and raises it up that face onto the top, letting contact do the alignment. In 256 test episodes, 91 % of presses succeeded against 67 % of direct lifts, taking about the same time.

## 9. How this relates to your other data

- **The 116-episode teleop demo** (Newton `body_q`, DFS URDF order, xyzw, Z up, 1/300 s):
  - same quaternion order and up axis;
  - different rate (20 Hz here) and body order (the PhysX articulation's: link0…7, hand, two fingers);
  - the cubes are appended as the last two bodies here.
- **The stu78 DAgger rollout** (20 Hz, Newton `body_label`): same rate. Body names here are bare link names, not Newton labels. I have not seen that file, so map names by link, not by index.
- **The two-arm reorientation data** (session_013qbEgfLEFgW5qRUvC513nG): not from this work, and I don't know its format. Ask that session.
