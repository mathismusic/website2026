# Two-arm pour with paid glimpses (f = 0 vs f = 16): 3D replay data

Location: `acadia:/home/krishna/Documents/sim2real/website_rollouts/pour/` (user `krishna`). Prepared 2026-12-19 by the pour
session. Same format as `../cube_press_b16/` where the tasks agree; the differences are listed in Section 10.

## 1. What the data is

- **Sim:** Isaac Lab on the PhysX backend (`isaaclab_tasks_experimental_physx`), task fr3_pour, budget-sensing variant with a
  random free-read count ("FreeMix", env `Fr3PourBudgetConstrainedPhysX` with the constraint off).
  - Scene: a **Franka FR3** (base at the origin) holds a test tube; a **Franka Panda** (base at y = 0.8854 m) holds a beaker with
    100 mL of water. Both bases stand at z = 0 behind the table's far edge (table top at z = 0.135 m, from x = 0.31 m); the
    pour happens in the air above the table. No floor is modelled.
  - Success: at least 90 mL in the tube, held for 20 steps (1 s), with at most 0.1 mL spilled (curriculum row 10, the last).
- **Policy NR664** (FlashSAC, checkpoint `model_147200`). It sees the vessels only through *glimpses* (reads).
  - A read is each vessel's 8 box corners plus Gaussian noise, sigma = 0.125 x the beaker-brim-to-tube-rim distance, then a
    least-squares rigid box fit per vessel. No latency.
  - The reset gives one free read; the policy may then request up to 20. The first **f** are free; each later one costs 0.2 of
    the end bonus of 4. Training drew f from {0, 1, 2, 4, 8, 16}; this eval pins it.
- **Eval:** the same 25 cold starts (deterministic, mean actions) at **f = 0** and at **f = 16**: 50 of 50 succeed.

  | | f = 0 | f = 16 |
  |---|---|---|
  | duration (median, range) | 9.20 s (8.25 to 11.00) | 9.45 s (8.20 to 11.15) |
  | glimpses requested (after the free reset read) | 2 in every episode | 13 to 15 (median 14) |
  | when | 1st: 8 to 24 rows before the water starts to flow; 2nd: 2 rows before to 10 rows after | 80 % while the water flows |
  | beaker touches the tube | 24 of 25 episodes, median 1.80 s | 25 of 25, median 1.65 s |
  | tube at the end / spilled | 98.3 to 100 mL / at most 0.024 mL (both f) | |

- **State, not render:** every pose is the physics state, read at each 20 Hz policy step: robot links from Isaac Lab
  `body_link_pose_w`, the beaker and the tube from `root_link_pose_w`. The water is the pour model's own analytic state
  (Section 6). Nothing comes from images.
- Source recordings: `video_rollout_freemix.py --fast` runs of 2026-12-09 (rainier, stage17 tree), `NR664_m147200_f0` and
  `NR664_m147200_f16` under `/data01/kagaram2/tmp/nr664_replays/out/`.

## 2. Files

| File | What it is |
|---|---|
| `pour_rollouts.npz` | all 50 episodes: poses of every moving body per row, the water, glimpses, contact (fields below) |
| `scene_meshes.json` | the sim's own visual meshes, each in its body's frame, plus the camera and the vessel bores (Section 5) |
| `replay_featured.html` | reference replay of the 6 featured episodes (3 starts x f = 0, 16); open in a browser (orbit, scrub, play) |
| `replay_template.html`, `build_replay.py` | its source: `python build_replay.py pour_rollouts.npz scene_meshes.json out.html [episode ...]` |
| `export_pour_rollouts.py` | how the npz and json were made from the recordings |
| `replay_frames.png` | the reference replay, headless: start 10 at f = 0, rows 0, 120, 150, and f = 16 row 150 (not a sim render) |

`pour_rollouts.npz`, per **episode** (50):

| Key | Shape, type | Meaning |
|---|---|---|
| `ep_start`, `ep_len` | (50,) int | episode e = rows `ep_start[e] ... ep_start[e] + ep_len[e] - 1` |
| `outcome` | (50,) str | all `success` |
| `free_reads` | (50,) int | f: 0 for episodes 0 to 24, 16 for 25 to 49 |
| `start_index` | (50,) int | the cold start, 0 to 24; episodes e and e + 25 start from the same state |
| `contact_steps` | (50,) int | rows with beaker-tube contact |
| `featured` | (6,) int | 10, 35, 2, 27, 7, 32: starts 10, 2 and 7, each at f = 0 then f = 16 (the f = 0 lengths nearest the f = 0 median, 185 rows, among starts that touch at both f) |
| `source` | (50,) str | recording and env index |
| `dt` | float | 0.05 s per row (20 Hz) |

Per **row** (9458 rows):

| Key | Shape, type | Meaning |
|---|---|---|
| `poses` | (9458, 25, 7) float32 | per body: `[x, y, z, qx, qy, qz, qw]` |
| `body_names` | (25,) | `fr3_link0 ... fr3_link8, fr3_hand, fr3_leftfinger, fr3_rightfinger, panda_link0 ... panda_link7, panda_hand, panda_leftfinger, panda_rightfinger, beaker, tube` (the order of `poses` axis 1) |
| `mesh_keys` | (25,) | the matching `scene_meshes.json` keys: `fr3/<link>`, `panda/<link>`, `beaker`, `tube`. `fr3/fr3_link8` (the flange) has no visual mesh: give it an empty node |
| `water` | (9458, 4) float32 | beaker mL, tube mL, spilled mL, flow mL/s |
| `level` | (9458, 2) float32 | free-surface height [m] above the beaker's / tube's origin, along world up (Section 6) |
| `jet_p0`, `jet_v0` | (9458, 3) float32 | the jet's release point [m, env frame] and velocity [m/s] |
| `jet_q`, `jet_t` | (9458,) float32 | jet flow [m^3/s] (0 = no jet) and flight time [s] to the tube mouth's plane (or 0.25 m of fall) |
| `read_landed` | (9458,) int8 | 1 = a glimpse arrived in the observation made at this row (row 0: the free reset read) |
| `ghost_beaker`, `ghost_tube` | (9458, 7) float32 | where the policy's latest glimpse puts each vessel, as of the observation at this row (Section 7) |
| `contact_n` | (9458,) float32 | beaker-tube contact force [N] on the last physics substep of the step that produced this row; > 0 = touching |
| `arm_clearance_m` | (9458,) float32 | the smallest FR3-Panda distance [m] (collision-sphere model) |

## 3. Conventions

- **Frame:** the env frame (world minus this env's origin). Z is up, units are metres. The FR3 base (`fr3_link0`) is at the
  origin and the Panda base (`panda_link0`) at (0, 0.8854, 0), both at their recorded (constant) poses in every row.
- **Quaternions:** `[qx, qy, qz, qw]`, scalar **last**, unit, rotating the body frame into the env frame. three.js
  `quaternion.set(x, y, z, w)` takes them as they are.
- **Time:** row k of an episode is the state after k policy steps, at time k x dt. Row 0 is the reset state. The action the
  policy takes from row k's observation produces row k + 1.
- **Episode end (differs from the cube):** the **last row is logged**. Row `ep_len - 1` is the state in which the end was
  detected (the success check: 90 mL held for 20 steps), recorded after that step's physics and before the auto-reset.
  - Each env's later rows (its next episode) are not exported, so no row belongs to another episode.
  - The glimpse fields at the last row: `read_landed` = 0 (that row's observation belongs to the next episode); the ghosts keep
    their previous value.
  - At the last row the beaker is still tilted 91 to 99 deg over the tube with at most 1.7 mL left (in 8 of 50 episodes the
    jet is still trickling); the arms do not return to a rest pose. Holding the last row is accurate.
- **Precision:** float32 throughout; quaternions renormalised (they were within 1e-4 of unit length).

## 4. Fixed vs per step

| | Value |
|---|---|
| Table (fixed) | box 1.0 x 1.2 x 0.10 m: x 0.31 to 1.31, y -0.157 to 1.043, z 0.035 to 0.135 (**top at z = 0.135**); key `static` |
| Robot bases | FR3 at the origin, Panda at (0, 0.8854, 0), identity orientation |
| Vessels (in their own frame) | origin at the outer base centre, +z along the axis. Beaker: inner radius 32.9 mm, outer 34 mm, height 95.25 mm, a handle on +x (10 mm wide, z 25 to 75 mm, reaching x = +72 mm). Tube: inner radius 25 mm, outer 26.1 mm, height 162 mm |
| Camera (the approved pour paper videos) | position (1.63, 0.5, 0.93), target (0.43, 0.5, 0.49), **horizontal** FOV 52 deg, 16:9 (1280 x 720). The FOV is `video_rollout`'s default; I did not find it set otherwise in the paper-video command |
| `camera_close` (the `--fast` pages) | position (1.03, 0.5, 0.71), same target, horizontal FOV 52 deg, 16:9 |
| Per step | 23 robot link poses, the beaker and tube poses, water, jet, glimpses, contact |

## 5. Meshes: `scene_meshes.json`

The same encoding as the cube's (the cube's exporter came from this one):

- `meshes`: a list of `{body, color, mesh: {p, i, nv, nf}}`. `p` is base64 of little-endian **int16** xyz triplets; each
  vertex is int16 x `mesh_q` (5e-5 m). `i` is base64 of little-endian **uint32** triangle indices, `nf` x 3 of them. `color`
  is the material's diffuse RGB in 0 to 1.
- **Each mesh is already in its body's frame**: apply the body's pose directly, no offset. Body keys: `fr3/<link>`,
  `panda/<link>`, `beaker`, `tube`, and `static` (the table, already in the env frame: draw at the identity). One body can own
  several entries (one per colour); put them all under the same node.
- Robot meshes: the sim's USD visual geometry, decimated by 1.5 mm vertex clustering, collision shapes excluded. Vessels and
  table: not decimated. The vessels are glass in the sim; the reference replay draws them at opacity 0.32 so the water shows.
- Also in the json: `camera`, `camera_close`, `body_names`, `mesh_keys`, `g` (9.81), `vessels` (the bores for the water) and
  `ghosts` (sizes and colours for the glimpses).

## 6. Water (no particles: an analytic model)

The sim's water is a reduced model, not particles: a volume in each vessel and a jet. To draw it as the sim's pages do:

- **Water in a vessel:** in the vessel's frame, a cylinder of the bore radius `vessels.<k>.r` from z = `z0` to `z1` along +z,
  clipped by a **world-horizontal** plane at world height `vessel origin z + level[k]`, keeping what is below. Hide it when
  `water` < 0.05 mL. In three.js: `mat.clippingPlanes = [new THREE.Plane(new THREE.Vector3(0, 0, -1), originZ + level)]` and
  `renderer.localClippingEnabled = true`. Clipping planes are in world coordinates: under a y-up root group (rotation.x = -pi/2)
  use the normal (0, -1, 0) and the constant unchanged.
- **The jet** (when `jet_q > 0` and `jet_t > 0`): the ballistic curve `p(t) = jet_p0 + jet_v0 t - 0.5 g t^2 z` for t in
  [0, `jet_t`], drawn as a tube of radius `sqrt(jet_q / (pi |jet_v0|))`, clamped to 1.2 to 5 mm.
- The model only represents volumes, so the free surface is always flat and horizontal; there is no slosh.

## 7. Glimpses and contact (optional overlays)

- **Glimpses:** `ghost_beaker` / `ghost_tube` give, at each row, the pose of the vessel that the policy's latest glimpse implies
  (the noisy fitted box), in the vessel's own frame convention. Draw a translucent cylinder of `ghosts.<k>.r` x `ghosts.<k>.h`
  standing on that origin. It jumps when `read_landed` = 1. The offset between the ghost and the real vessel is the policy's
  position error at that moment. The yaw about a vessel's axis is meaningless (a cylinder).
- **Contact:** `contact_n > 0` marks rows where the beaker touches the tube. Over the contact rows (5th to 95th percentile) the
  beaker is tilted 68 to 97 deg and its lip (lowest brim point) is 4 to 15 mm above the tube's mouth plane, 4 to 23 mm from the
  tube's axis, so over the opening. Contact starts a median 5 rows after the water starts to flow.

## 8. Reconstruction recipe (what `replay_template.html` does)

```js
// meshes: one THREE.Group per body key; "static" goes straight into the scene (identity)
const p16 = new Int16Array(bytes(m.mesh.p).buffer), pos = Float32Array.from(p16, v => v * scene.mesh_q);
geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
geo.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes(m.mesh.i).buffer), 1));
geo.computeVertexNormals();
// per row k: body b's node takes poses[k][b] (mesh_keys order)
node.position.set(p[0], p[1], p[2]);
node.quaternion.set(p[3], p[4], p[5], p[6]);       // x, y, z, w
// camera: z up; three.js wants the vertical FOV
camera.up.set(0, 0, 1);
camera.fov = 2 * Math.atan(Math.tan(hfov / 2) / aspect) * 180 / Math.PI;
```

- Y-up scenes: one root group with `rotation.x = -pi/2` (and the clipping-plane change in Section 6).
- Smoother playback: interpolate between rows (50 ms apart), lerp positions, slerp quaternions; the water fields lerp too.
- URL options of the reference replay: `?ep=<episode>&k=<row>` (paused), `?still=WxH`, `?cam=close`, `?ghost=0`.

## 9. Verification: NOT against the sim camera

- **Not verified against an Isaac Sim render.** These recordings were made without cameras, and no Isaac render of the same
  episodes exists. I have not reproduced the cube's silhouette check for this task.
- What was checked:
  - The exporter asserts that every exported value equals the recording's value for the same env and row, that rows 0 and 1
    repeat the reset read (the basis of the one-row shift of the glimpse fields), and that the table sits at the env-frame
    identity.
  - `replay_featured.html` was rendered headless at rows 0, 120 and 150. The FR3 (left from this camera) holds the tube, the
    Panda (right) holds the beaker, the water leaves the beaker on the jet and fills the tube, and the f = 0 glimpse at row 0 sits
    visibly off the beaker.
- The meshes and poses come from the same exporter and the same Isaac Lab pose fields as the cube's verified data, but that does
  not prove this scene. A short Isaac camera render of one of these starts would allow the same check (it needs a GPU run).

## 10. Differences from the cube data

- Two robots: mesh keys `fr3/<link>` and `panda/<link>` (the cube's are `robot/<link>`); body names keep the robot prefix.
- The last row (the end state) is logged, so an episode of L steps has L + 1 rows. The cube's episodes stop one row earlier.
- 16:9 camera (the cube's is 4:3), same horizontal-FOV convention.
- Extra per-row fields: the water and jet, glimpse ghosts, contact force, arm clearance. The cube's `reads_left` here is
  `read_landed` (one flag per glimpse, not a counter).

## 11. Caption

> Two arms pour 100 mL from a beaker into a test tube, seeing the vessels only through noisy glimpses. When every glimpse costs
> (f = 0) the policy buys just two, one under a second before the pour and one as the water starts to flow; given 16 free
> (f = 16) it takes about 14, mostly during the pour. Both fill the tube from all 25 starts in about the same time.
