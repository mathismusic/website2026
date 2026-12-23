import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { OutlineEffect } from 'three/addons/effects/OutlineEffect.js';
import { buildWoods, trail, river, RIVER_WIDTH, CYCLE_DIST } from './woods.js';
import { blocksSight, nearestDistance } from './sightlines.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { simulateRide } from './ride.js';
import { oncePerLap, backToBack } from './replay.js';
import { createWater } from './pour.js';
import { CAPTIONS } from './captions.js';

// Each scene's GLB has its origin at the scene centre (Y-up, character facing -Z).
// Yaw each scene so the side you see from the track faces the sun (SUN_OFFSET points +X, -Z).
// `look` is the bone the rider's gaze is drawn to; `id` keys its caption in captions.js.
const SCENES = [
  // Krishna at his desk typing his own caption into a code editor (web/assets/typing_keys.json: every key press and
  // character, one lap long); the keyboard's keys and the monitor follow the same timeline.
  { id: 'desk', file: 'desk.glb', clip: 'typing', typing: 'typing_keys.json', look: 'head', position: [0, 0, 0], yaw: 0 },
  // The climber is switched off until the climbing itself is fixed; the piano has its spot.
  // { id: 'boulder', file: 'boulder.glb', clip: 'ascent', look: 'chest', pingPong: true, position: [-5, 0, -6], yaw: Math.PI / 2 },
  // On the pond's north bank, head pointing the way the cart goes, right side (mug, page hand) toward the track.
  { id: 'reading', file: 'reading.glb', clip: 'reading', look: 'head', position: [1.5, 0, 16.9], yaw: Math.PI / 2 },
  // The FinrayCubeStack cell (realistic materials), replaying the B=16 press policy, in its own spot
  // at the forest edge beside the slow descent after the desk (the cart passes ~1.7 m from the cell's
  // bounding box at ~7 km/h). Raised by the bench height (must match BENCH_HEIGHT in
  // blender/scene_robot.py); yaw lines the robot's +x (towards the table) up with the track, so riders
  // see the arm reach side-on, from the sunlit side.
  { id: 'press', file: 'robot.glb', replay: 'robot_demo.json', look: 'panda_hand', realistic: true, position: [0.4, 0.615, 7.1], yaw: -0.962 },
  // IsaacGym's humanoid policy sprinting on a treadmill, west of the curve after the woods (the cart coasts
  // it at ~2.5 m/s). Raised by BELT_TOP in blender/scene_humanoid.py; yaw = pi/2 points its run (+x) the way
  // the cart goes (-z), so you see it side-on from the sunlit east.
  { id: 'humanoid', file: 'humanoid.glb', replay: 'humanoid_run.json', look: 'torso', realistic: true, position: [-17.5, 0.14, 8.0], yaw: Math.PI / 2 },
  // Two arms pouring water from a beaker into a test tube (the pour policy, NR664), in the mouth of the robot loop's
  // hairpin: you watch it after the press, and the water flows as you round the tip, 3-4 m away. Same bench height as
  // the cube cells; yaw turns the arms' reach (+x) towards the tip, so you face both arms across the table with the
  // pour between them, and neither arm hides the vessels as you come up to it.
  { id: 'pour', file: 'pour.glb', replay: 'pour_demo.json', look: 'beaker', realistic: true, position: [4.8, 0.615, 10.6], yaw: -Math.PI / 6 },
  // You teleoperating a second FinrayCubeStack cell in a Quest 3, replaying a recorded teleop demo: hand
  // tracking, your right wrist drives the gripper 1:1 and a fist closes it (blender/scene_teleop.py). West of
  // the lift's foot, robot reaching -z, you on its far side; same bench height as the policy's cell.
  // Two Kuka arms with Allegro hands passing a stick from hand to hand to match one target pose after another (the
  // paper's RAgger policy), at the centre of the upper loop: you look down on it from the lift, crest above it and
  // dive around it on the drop, whose curve is centred near here (so it stays beside you through the dive). On the
  // ground like the sim (bases at y = 0); yaw shows riders on the lift the side the sim's own camera saw.
  { id: 'twoarm', file: 'twoarm.glb', replay: 'twoarm_demo.json', look: 'object__object', realistic: true, position: [1.3, 0, -9.6], yaw: -Math.PI / 2 },
  // Krishna's piano, in a clearing just south of the desk (home), its keys replaying the notes transcribed from his phone
  // video of "On My Way" (web/assets/piano_keys.json, one lap long). Seen down the brake run from the treble side,
  // with the lid open towards you; on the ground (the model's floor is at y = 0).
  // Beside the lift: you climb towards it for its gaze window, seeing him from his right-front over the open lid. 3.5 m
  // west of the lift, as close as it can be without the car's own front hiding his hands as you look down from the lift.
  { id: 'piano', file: 'piano.glb', clip: 'piano', keys: 'piano_keys.json', look: 'keys', realistic: true, position: [-6, 0, -6], yaw: -Math.PI / 12 },
  { id: 'teleop', file: 'robot.glb', replay: 'teleop_demo.json', clip: 'teleop', headset: true, look: 'panda_hand', realistic: true, position: [-5.2, 0.615, 1.3], yaw: Math.PI / 2 },
];
const GLANCE = 2.5;        // s after passing the humanoid that the gaze stays on it
const STACK_HOLD = 0.5;    // s the gaze stays on a finished demo before moving on
const PIANO_WATCH = 0.5;   // s after passing the piano that the gaze turns to the two-arm cell
const TWOARM_INTO = 6;     // s into its episode the two-arm policy is when the gaze reaches it (hand-offs in full swing)
const TELEOP_LEAD = 1;     // s after the gaze turns from the humanoid that the teleop demo starts: the ~165 deg head turn
                           // takes ~2.5 s (measured) and the demo's reach covers its first 1.6 s, so the grasp is in view
const BELT_TILE = 1.2;     // m of belt per texture repeat; must match TILE in blender/scene_humanoid.py
// The base RealSense (a D415), from the hand-eye calibration (~/calib.txt on everglades, Tsai-Lenz): the camera's
// pose in the robot base frame (Z-up), OpenCV camera axes (+z forward, +y down). D415 depth: 65 x 40 deg, 16:9.
const REALSENSE = { position: [0.8517, 0.3399, 0.4785], quaternion: [-0.3653, -0.8122, 0.4249, 0.1624], fov: 40 };
// The wrist D405 (the box on the hand in blender/scene_robot.py): the centre of its front face in the hand frame,
// looking along the hand's +z (towards the fingertips), image up = the hand's +x. D405 depth: 87 x 58 deg, 16:9.
const WRIST = { position: [0.060, 0, 0.023], fov: 58 };
const SENSOR_ASPECT = 16 / 9;
const KEY_TRAVEL = 0.003;  // m a keyboard key goes down
const TYPING_LEAD = 2;     // s of typing done as you reach the desk's brake run, until a pause or caption puts it out of step
const KEY_DIP = { white: 0.0667, black: 0.1054 };
const PEDAL_PRESS = Math.asin(0.010 / 0.08); // rad: the ball of his foot, 8 cm in front of the sustain pedal's hinge, pushes it 1 cm down
const PEDAL_RAMP = 0.06;                    // s to press it down and to let it up // rad: a 10 mm dip at the front of a 150 / 95 mm key (blender/scene_piano.py)
const BLACK_KEYS = new Set([1, 3, 6, 8, 10]);    // pitch classes of the black keys
// Closed track (x, y = rail-top height, z), a Catmull-Rom spline through each point. `zone` applies
// from that point to the next (consecutive points with the same zone form one zone): brake (slow
// past the desk), pace (a tyre-drive booster holding the runner's speed), lift (chain hill).
const TRACK = [
  { p: [2.6, 1.2, -3.0], zone: 'brake' },
  // After a brake the car can only coast downhill (at 1.8 m/s it climbs ~0.17 m), so from the desk
  // through the woods to the lift the track gently descends. Around the robot loop a brake holds it to a crawl
  // (loop: its speed is solved below so the press and the pour get ROBOT_TIME).
  { p: [2.6, 1.2, 3.0], zone: 'loop' }, { p: [5.0, 1.05, 7.0], zone: 'loop' }, { p: [9.0, 0.95, 10.5], zone: 'loop' },
  // The woods: tyres launch the car after the runner (chase), hold it at their pace alongside them (pace), and a trim
  // brake lets them go as the woods end, back to the old coasting speed for the humanoid and the teleop cell.
  { p: [7.0, 0.9, 12.8], zone: 'chase' }, { p: [0.5, 0.9, 12.8], zone: 'chase' }, { p: [-6.0, 0.9, 12.8], zone: 'pace' },
  { p: [-12.0, 0.9, 12.8], zone: 'trim' }, { p: [-14.0, 0.8, 9.5] }, { p: [-10.5, 0.8, 4.0] },
  { p: [-2.6, 0.9, 4.0], zone: 'lift' }, { p: [-2.6, 3.0, -6.0], zone: 'lift' },
  { p: [-2.3, 7.0, -12.5], zone: 'lift' }, // the chain carries the car right over the crest, and pauses there (crestHold)
  // The drop pulls out over a long curve: vertical G ~ 1 + v^2/(g R), so R must stay above ~4.5 m at 38 km/h.
  { p: [-0.5, 7.3, -13.8] }, { p: [2.6, 5.0, -13.6] }, { p: [5.2, 2.6, -11.0], zone: 'brake' },
  { p: [4.8, 1.5, -7.0], zone: 'brake' }, // braking from the bottom of the drop: ~11 m to slow from 38 km/h
];
const V_LIFT = 2.6;        // chain-lift speed, m/s: you watch the teleop cell at its foot and then the piano
const V_BRAKE = 2.4;       // speed past the desk
const BRAKE_DECEL = 5;     // m/s^2 (~0.5 g), magnetic brakes
const BOOSTER_ACCEL = 5;   // m/s^2 (~0.5 g), tyre drive in the woods: a launch after the runner, then easing to their pace
const CHASE = 1.6;         // the chase drive's target, in runner speeds
const V_TRIM = 2.0;        // m/s after the woods (the old woods speed, so the humanoid and teleop keep their time)
const LIFT_ACCEL = 1.5;    // m/s^2, how hard the chain picks up a car that arrives slower than it
const BANK_MAX = 1.05;     // rad (60 deg)
const RAIL_HALF_GAUGE = 0.40; // must match RAIL_X in blender/scene_cart.py
const REST_PITCH = -0.2;      // look slightly down by default, so the cart and the track ahead are in view
const CLIMB_PAUSE = 2;        // seconds the climber rests at the top and at the bottom
const RUNNER_LAPS = 2;        // the runner laps the trail this many times per ride lap (6-minute-mile pace)
const RUNNER_LEAD = 0.3;      // metres the runner is ahead of you where you catch them (the cart is down to their pace)
const RUNNER_WATCH = 2.5;     // s before you catch them that the gaze turns to the runner (a ~155 deg turn from the pour)
// The lap is the piano passage's length (tools/export_piano_notes.py DURATION; the desk's typing loops on it too).
const LAP_TARGET = 38.8;
// Around the robot loop the car slows to a crawl, just long enough to watch the press policy from just before its
// grasp until the cubes are stacked (and a hold), then the pour from POUR_FROM to its end (all of its water), each after
// a head turn.
const PRESS_FROM = 3.8, PRESS_TURN = 0.8;  // s into robot_demo.json when you see it (its red cube moves at 4.65); head turn
const PRESS_STACKED = 8.75;                // s into robot_demo.json: its transit's end, red settled on green
const POUR_FROM = 4.0, POUR_TURN = 0.6;    // s into pour_demo.json when you see it (its water runs 6.45-8.75); head turn
const POUR_LENGTH = 9.2;                   // s, pour_demo.json
const ROBOT_TIME = PRESS_TURN + (PRESS_STACKED - PRESS_FROM) + STACK_HOLD + POUR_TURN + (POUR_LENGTH - POUR_FROM);
const GAZE_NEAR = 4, GAZE_FAR = 11;  // a scene fully holds your gaze within 4 m, none beyond 11 m
const GAZE_MAX = 2.1, GAZE_FADE = 0.35; // and lets go between 100 and 120 degrees from straight ahead
const GAZE_RATE = 2;                    // 1/s: how quickly the head turns to follow (spring-like)
const GAZE_MAX_SPEED = 2;               // rad/s (~115 deg/s), a brisk head turn; avoids whip-pans

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.toneMapping = THREE.NeutralToneMapping; // camera-like response for the realistic robot cell; toon materials opt out
renderer.localClippingEnabled = true; // the pour's water surfaces are clipped by a horizontal plane (web/pour.js)
document.body.appendChild(renderer.domElement);
const outline = new OutlineEffect(renderer, { defaultThickness: 0.004 });

const SKY = '#d8e4dc'; // a pale, misty sage: the forest's air (must match the page background in index.html)
const scene = new THREE.Scene();
scene.background = new THREE.Color(SKY);
scene.fog = new THREE.Fog(SKY, 20, 80); // fades the far forest into the mist
// near 0.08 m (the cart's bar is ~0.3 m from the eye): depth precision scales with it, and the river's layers need it
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.08, 120);

scene.add(new THREE.AmbientLight('#fff6e8', 1.0));
// Image-based light for the realistic (physically based) robot cell; toon materials ignore it.
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.8;
const SUN_OFFSET = new THREE.Vector3(2, 4, -1); // fixed light direction
const sun = new THREE.DirectionalLight('#fff1d6', 2.5);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7 });
sun.shadow.normalBias = 0.02; // removes self-shadowing streaks ("shadow acne") on curved parts
scene.add(sun, sun.target);

// Three flat light bands: the "toon" look. Blender's shaders don't survive glTF,
// so the look is applied here by swapping every material.
const gradientMap = new THREE.DataTexture(new Uint8Array([90, 170, 255]), 3, 1, THREE.RedFormat);
gradientMap.minFilter = gradientMap.magFilter = THREE.NearestFilter;
gradientMap.needsUpdate = true;
const toon = (color) => new THREE.MeshToonMaterial({ color, gradientMap, toneMapped: false });

function toToon(mat) {
  if (mat.name === 'screen') return new THREE.MeshBasicMaterial({ color: mat.emissive, toneMapped: false });
  return toon(mat.color);
}

const ground = new THREE.Mesh(new THREE.CircleGeometry(150, 64).rotateX(-Math.PI / 2), toon('#a9b981')); // forest floor
ground.receiveShadow = true;
scene.add(ground);

// ---- track: spline and arc-length samples ----
const track = new THREE.CatmullRomCurve3(TRACK.map((k) => new THREE.Vector3(...k.p)), true);
track.arcLengthDivisions = 3000;
const N = 3000;
const L = track.getLength(), ds = L / N;
const samples = Array.from({ length: N + 1 }, (_, i) => track.getPointAt(i / N));
const tangents = samples.map((_, i) => track.getTangentAt(i / N));

// ---- ride: Newton's second law along the track (web/ride.js) ----
const nearestSample = (p) => samples.reduce((b, q, i) => (q.distanceTo(p) < samples[b].distanceTo(p) ? i : b), 0);
const keyIndex = TRACK.map((k) => nearestSample(new THREE.Vector3(...k.p)));
const zones = [];
TRACK.forEach((k, i) => {
  if (!k.zone) return;
  const to = keyIndex[(i + 1) % TRACK.length];
  if (TRACK[i - 1]?.zone === k.zone) zones.at(-1).to = to;
  else zones.push({ kind: k.zone, from: keyIndex[i], to });
});
if (zones.length > 1 && zones.at(-1).kind === zones[0].kind && zones.at(-1).to === zones[0].from) {
  zones[0].from = zones.pop().from; // the same zone continues across the lap's start
}
const span = Math.round(1 / ds);
const curvature = tangents.map((_, i) => // dT/ds from tangents 1 m either side
  tangents[(i + span) % N].clone().sub(tangents[(i - span + N) % N]).divideScalar(2 * span * ds));
const drives = (vRun) => zones.map((z) => ({
  from: z.from, to: z.to,
  ...{ lift: { kind: 'lift', speed: V_LIFT, maxAccel: LIFT_ACCEL, dwell: crestHold },
    brake: { kind: 'brake', speed: V_BRAKE, maxAccel: BRAKE_DECEL },
    chase: { kind: 'booster', speed: CHASE * vRun, maxAccel: BOOSTER_ACCEL },
    pace: { kind: 'booster', speed: vRun, maxAccel: BOOSTER_ACCEL },
    trim: { kind: 'brake', speed: V_TRIM, maxAccel: BRAKE_DECEL },
    loop: { kind: 'brake', speed: vLoop, maxAccel: BRAKE_DECEL } }[z.kind],
}));
// Start the simulation mid-lift, where the chain fixes the speed, so the lap closes on itself.
const liftZone = zones.find((z) => z.kind === 'lift');
const midLift = (liftZone.from + Math.round(((liftZone.to - liftZone.from + N) % N) / 2)) % N;
const rideWith = (vRun, bank) => simulateRide({
  ds, y: samples.map((p) => p.y), tangent: tangents, curvature, zones: drives(vRun), bank,
  params: { start: midLift, v0: V_LIFT },
});

// The runner covers RUNNER_LAPS trail lengths per lap, so you meet them every lap. The robot loop's crawl speed is
// solved (bisection; a slower crawl only delays the catch) so the time from leaving the desk's brake to the runner
// glance is ROBOT_TIME, then the chain's pause at the crest takes up whatever is left of LAP_TARGET.
const trailLength = trail.getLength();
const vRun = RUNNER_LAPS * trailLength / LAP_TARGET;
const brakeAt = zones.find((z) => z.kind === 'brake'), paceAt = zones.find((z) => z.kind === 'pace');
const catchTime = (r) => { let c = paceAt.from; while (r.v[c] > 1.01 * vRun && c !== paceAt.to) c = (c + 1) % N; return r.t[c]; };
let vLoop, crestHold = 0;
let lo = 0.2, hi = 4;
for (let k = 0; k < 40; k++) {
  vLoop = (lo + hi) / 2;
  const r = rideWith(vRun);
  if (catchTime(r) - RUNNER_WATCH - r.t[brakeAt.to] > ROBOT_TIME) lo = vLoop; else hi = vLoop;
}
vLoop = (lo + hi) / 2;
crestHold = LAP_TARGET - rideWith(vRun).lap;
if (crestHold < 0) throw new Error(`the lap is ${(-crestHold).toFixed(2)} s over LAP_TARGET even without the crest pause`);
let ride = rideWith(vRun);
if (ride.stall) throw new Error(`the car stalls at sample ${ride.stall.index}: lower that hill by ${ride.stall.shortfall.toFixed(2)} m`);
const speed = ride.v, times = ride.t, LAP = ride.lap;

// ---- banking: the angle at which the felt force points straight down through the seat ----
// (no sideways push), from the simulation, capped at BANK_MAX and smoothed over +-1.5 m.
const smoothSpan = Math.round(1.5 / ds);
const zeroLateral = ride.bankZeroLateral.map((a) => THREE.MathUtils.clamp(a, -BANK_MAX, BANK_MAX));
const bank = zeroLateral.map((_, i) => {
  let sum = 0;
  for (let k = -smoothSpan; k <= smoothSpan; k++) sum += zeroLateral[(i + k + N) % N];
  return sum / (2 * smoothSpan + 1);
});
ride = rideWith(vRun, bank); // same speeds; now also the G-forces felt in the banked cart

// Cart frame at arc-length fraction u: forward along the track, up tilted by the bank angle.
function frameAt(u) {
  const forward = track.getTangentAt(u);
  const flatRight = new THREE.Vector3().crossVectors(forward, THREE.Object3D.DEFAULT_UP).normalize();
  const flatUp = new THREE.Vector3().crossVectors(flatRight, forward);
  const x = u * N, i = Math.floor(x) % N;
  const phi = THREE.MathUtils.lerp(bank[i], bank[(i + 1) % N], x - Math.floor(x));
  const up = flatUp.clone().multiplyScalar(Math.cos(phi)).addScaledVector(flatRight, Math.sin(phi));
  const right = new THREE.Vector3().crossVectors(forward, up);
  return { position: track.getPointAt(u), forward, right, up };
}

function uAtTime(t) { // arc-length fraction reached at lap time t (binary search, then interpolate)
  let a = 0, b = N;
  while (b - a > 1) { const m = (a + b) >> 1; if (times[m] <= t) a = m; else b = m; }
  return (a + (t - times[a]) / (times[b] - times[a])) / N;
}

// ---- track geometry ----
function tube(points, radius, color) {
  const geo = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, true), points.length, radius, 6, true);
  const mesh = new THREE.Mesh(geo, toon(color));
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}
{
  const left = [], right = [], spine = [];
  for (let i = 0; i < 1200; i++) {
    const f = frameAt(i / 1200);
    left.push(f.position.clone().addScaledVector(f.right, -RAIL_HALF_GAUGE).addScaledVector(f.up, -0.04));
    right.push(f.position.clone().addScaledVector(f.right, RAIL_HALF_GAUGE).addScaledVector(f.up, -0.04));
    spine.push(f.position.clone().addScaledVector(f.up, -0.22));
  }
  scene.add(tube(left, 0.04, '#c8553d'), tube(right, 0.04, '#c8553d'), tube(spine, 0.07, '#c8553d'));

  const tie = new THREE.BoxGeometry(2 * RAIL_HALF_GAUGE + 0.1, 0.04, 0.08);
  const post = new THREE.CylinderGeometry(0.06, 0.06, 1, 8);
  const riverPts = river.getSpacedPoints(1000).flatMap((p) => [p.x, p.z]);
  const timber = toon('#7a5a3c'), beam = new THREE.BoxGeometry(1, 0.08, 0.08), leg = new THREE.BoxGeometry(0.1, 1, 0.1);
  const ties = Math.floor(L / 0.7);
  for (let i = 0; i < ties; i++) {
    const f = frameAt(i / ties);
    const t = new THREE.Mesh(tie, toon('#8a8580'));
    t.position.copy(f.position).addScaledVector(f.up, -0.1);
    t.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(f.right, f.up, f.forward.clone().negate()));
    scene.add(t);
    const riverDist = nearestDistance(riverPts, f.position.x, f.position.z);
    if (riverDist < RIVER_WIDTH / 2 + 1.2) { // a timber trestle bent under every tie over the river and its banks (decoration)
      const top = [-1, 1].map((side) => f.position.clone().addScaledVector(f.right, side * (RAIL_HALF_GAUGE + 0.12)).addScaledVector(f.up, -0.12));
      for (const p of top) {
        const l = new THREE.Mesh(leg, timber);
        l.scale.y = p.y;
        l.position.set(p.x, p.y / 2, p.z);
        l.castShadow = true;
        scene.add(l);
      }
      const cap = new THREE.Mesh(beam, timber), brace = new THREE.Mesh(beam, timber);
      cap.position.lerpVectors(top[0], top[1], 0.5);
      cap.scale.x = top[0].distanceTo(top[1]) + 0.1;
      cap.lookAt(top[1]); cap.rotateY(Math.PI / 2);
      const foot = top[0].clone().setY(0); // corner to corner across the bent
      brace.position.lerpVectors(foot, top[1], 0.5);
      brace.scale.x = foot.distanceTo(top[1]);
      brace.lookAt(top[1]); brace.rotateY(Math.PI / 2);
      cap.castShadow = brace.castShadow = true;
      scene.add(cap, brace);
    }
    if (i % 5 === 0 && riverDist > RIVER_WIDTH / 2) { // a support post every ~3.5 m, from the spine down to the ground (not in the water)
      const top = f.position.clone().addScaledVector(f.up, -0.22);
      const p = new THREE.Mesh(post, toon('#f4efe6'));
      p.scale.y = top.y;
      p.position.set(top.x, top.y / 2, top.z);
      p.castShadow = true;
      scene.add(p);
    }
  }
}

// ---- scenes ----
const groups = SCENES.map((s) => {
  const group = new THREE.Group();
  group.position.fromArray(s.position);
  group.rotation.y = s.yaw;
  group.updateMatrixWorld();
  scene.add(group);
  return group;
});

// Runner: placed so that where the chase ends (the cart has come down to their pace) they are RUNNER_LEAD ahead
// of the cart's nearest trail point; from there you run side by side to the end of the woods.
const pace = zones.find((z) => z.kind === 'pace');
let caught = pace.from;
while (speed[caught] > 1.01 * vRun && caught !== pace.to) caught = (caught + 1) % N;
const trailU = (p) => { // arc-length fraction of the trail point nearest p (plan view)
  let best = 0, bestD = Infinity;
  for (let i = 0; i <= 1000; i++) { const q = trail.getPointAt(i / 1000), d = Math.hypot(q.x - p.x, q.z - p.z); if (d < bestD) { bestD = d; best = i / 1000; } }
  return best;
};
const runnerStart = trailU(samples[caught]) * trailLength + RUNNER_LEAD - vRun * times[caught];
const runnerDistance = (t) => THREE.MathUtils.euclideanModulo(runnerStart + vRun * t, trailLength);

// The robot loop: from leaving the desk's brake to the foot of the lift, the track circles the press policy's
// cell. The gaze follows a plan through it (see gazePlan): the press, the pour, the runner as you pass them, the
// humanoid, then the teleop cell at the lift's foot.
const brakeZone = zones.find((z) => z.kind === 'brake');
const robotLoop = { from: times[brakeZone.to], to: times[liftZone.from] };
const replayGroup = (replay) => groups[SCENES.findIndex((s) => s.replay === replay)];
const passTime = (replay) => times[nearestSample(replayGroup(replay).position)]; // lap time of your closest approach
const humanoidPass = passTime('humanoid_run.json');
const runnerGlance = times[caught] - RUNNER_WATCH; // when the gaze turns from the pour to the runner you're chasing
const humanoidGlance = times[zones.find((z) => z.kind === 'trim').to]; // ... to the humanoid, once the trim brake has let the runner go
const teleopGlance = humanoidPass + GLANCE;     // ... from the humanoid to the teleop cell
const pianoPass = times[nearestSample(groups[SCENES.findIndex((s) => s.id === 'piano')].position)];
const twoarmGlance = pianoPass + PIANO_WATCH; // ... from the piano to the two-arm cell, until the drop ends

// When each recording starts on the lap clock, and how it plays (web/replay.js).
const schedules = {
  // The press policy: PRESS_FROM into its episode (just before the grasp) a head turn after the gaze reaches it, as
  // you leave the desk's brake; holds the stack and resets while you are on the lift, with the cell far behind you.
  'robot_demo.json': (length) => {
    const start = times[brakeZone.to] + PRESS_TURN - PRESS_FROM;
    return { start, played: oncePerLap(start, times[midLift], length, LAP) };
  },
  // The humanoid: episodes back to back as the sim runs them (each reset respawns it in the air), the first
  // as your gaze turns to it; the resets fall while you are far away.
  'humanoid_run.json': (length) => ({ start: humanoidGlance, played: backToBack(humanoidGlance, length, LAP) }),
  // The pour: ends as the gaze leaves it for the runner (its last 0.45 s, after the water, is the hold; the crawl's
  // speed makes the gaze arrive from the press POUR_FROM into it); resets at the crest, far behind you.
  'pour_demo.json': (length) => {
    const start = runnerGlance - length;
    return { start, played: oncePerLap(start, times[liftZone.to], length, LAP) };
  },
  // The two-arm policy: its episode back to back, TWOARM_INTO seconds in when the gaze reaches it; the jump back to
  // its first frame falls while you are in the woods, far away.
  'twoarm_demo.json': (length) => {
    const start = twoarmGlance - TWOARM_INTO;
    return { start, played: backToBack(start, length, LAP) };
  },
  // The teleop demo: starts TELEOP_LEAD after the gaze turns from the humanoid to it, so the grasp is not
  // missed; resets at the crest, far behind you.
  'teleop_demo.json': (length) => {
    const start = teleopGlance + TELEOP_LEAD;
    return { start, played: oncePerLap(start, times[liftZone.to], length, LAP) };
  },
};

// ---- loading ----
const loader = new GLTFLoader();
const idleMixers = [];
let cart, eye, climber, runner, woods, piano, desk;
const replays = {}; // by recording: { demo, length, look, nodes, start, played(t), belt?, person? (the avatar on the same clock), water? }
const lookTargets = []; // bones the automatic gaze is drawn to
let gazePlan = [];      // [lap time from which it applies, () => world point to look at, or null for the blend], in time order
const captionTargets = []; // { id, object, precise? }: what hovering or tapping can pick (precise: hit its meshes, not its box)
let gazeLast = null, gazeRate = { yaw: 0, pitch: 0 }; // the auto gaze's own angular velocity (smoothed)

function prepare(gltf, realistic = false) {
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (realistic) o.material.userData.outlineParameters = { visible: false }; // keep its own PBR material, no ink lines
    else o.material = toToon(o.material);
    o.castShadow = o.name !== 'Rug' && !o.material.transparent; // glass (the pour's vessels) casts no solid shadow
    o.receiveShadow = true;
  });
  return gltf;
}

function playClip(avatar, parent, name, headset = false) {
  const person = cloneSkinned(avatar.scene); // every scene shows its own copy of the one avatar, with its own skeleton
  person.traverse((o) => { if (o.isSkinnedMesh) o.frustumCulled = false; }); // bounds are cached at rest; clips move far
  person.getObjectByName('Headset').visible = headset;
  parent.add(person);
  const mixer = new THREE.AnimationMixer(person);
  const clip = THREE.AnimationClip.findByName(avatar.animations, name);
  return { person, mixer, action: mixer.clipAction(clip).play(), duration: clip.duration };
}

const files = [...new Set(SCENES.map((s) => s.file))]; // robot.glb serves two cells: load it once, clone per cell
const recordings = SCENES.filter((s) => s.replay || s.keys || s.typing).map((s) => fetch(`assets/${s.replay ?? s.keys ?? s.typing}`).then((r) => r.json()));
Promise.all([...['avatar.glb', 'cart.glb', 'trees.glb', ...files].map((f) => loader.loadAsync(`assets/${f}`)), ...recordings])
  .then(([avatar, cartGltf, treesGltf, ...rest]) => {
    const props = Object.fromEntries(files.map((f, k) => [f, prepare(rest[k], SCENES.find((s) => s.file === f).realistic)]));
    const demos = rest.slice(files.length);
    prepare(avatar, true); // the realistic avatar keeps its PBR materials (skin, hair, outfit), no ink lines
    cart = prepare(cartGltf).scene;
    eye = cart.getObjectByName('Eye');
    scene.add(cart);
    SCENES.forEach((s, i) => {
      const cell = props[s.file].scene.clone();
      groups[i].add(cell);
      if (s.keys) { // the piano: Krishna playing, his keys and the pedal replaying his notes, all on the lap clock
        piano = { data: demos.shift(), group: groups[i], keys: {}, person: playClip(avatar, groups[i], s.clip), look: cell.getObjectByName(s.look) };
        for (const [, , midi] of piano.data.keys) piano.keys[midi] ??= cell.getObjectByName(`key_${midi}`);
        piano.pedal = cell.getObjectByName('pedal_sustain');
        lookTargets.push(piano.look);
        return;
      }
      if (s.replay) { // a recorded simulation: each body's pose per frame
        const demo = demos.shift(), length = (demo.frames - 1) / demo.fps;
        const r = replays[s.replay] = {
          id: s.id, demo, length, look: cell.getObjectByName(s.look), nodes: demo.bodies.map((b) => cell.getObjectByName(b)),
          ...schedules[s.replay](length, demo), belt: demo.belt && cell.getObjectByName('Belt').material.map,
          water: s.id === 'pour' ? createWater(cell, demo) : null,
        };
        lookTargets.push(r.look);
        if (s.clip) { // the person operating it, on the recording's clock
          r.person = playClip(avatar, groups[i], s.clip, s.headset);
          lookTargets.push(r.person.person.getObjectByName('rightHand'));
        }
        return;
      }
      if (props[s.file].animations.length) { // animated props (book page, mug) loop in step with the person
        const m = new THREE.AnimationMixer(cell);
        for (const clip of props[s.file].animations) m.clipAction(clip).play();
        idleMixers.push(m);
      }
      const typing = s.typing ? demos.shift() : null;
      const p = playClip(avatar, groups[i], s.clip);
      lookTargets.push(p.person.getObjectByName(s.look));
      if (typing) desk = makeDesk(cell, typing, p);
      else if (s.pingPong) climber = { ...p, clock: 0 };
      else idleMixers.push(p.mixer);
    });
    runner = playClip(avatar, scene, 'run');
    lookTargets.push(runner.person.getObjectByName('chest'));

    const world = (o) => () => o.getWorldPosition(new THREE.Vector3());
    const teleop = replays['teleop_demo.json'], hand = teleop.person.person.getObjectByName('rightHand');
    const press = replays['robot_demo.json'], pressStacked = THREE.MathUtils.euclideanModulo(press.start + press.demo.transit[1], LAP);
    gazePlan = [
      [0, null],
      [robotLoop.from, world(press.look)],
      [pressStacked + STACK_HOLD, world(replays['pour_demo.json'].look)],
      [runnerGlance, world(runner.person.getObjectByName('chest'))],
      [humanoidGlance, world(replays['humanoid_run.json'].look)],
      // between the gripper and your hand driving it
      [teleopGlance, () => teleop.look.getWorldPosition(new THREE.Vector3()).add(hand.getWorldPosition(new THREE.Vector3())).multiplyScalar(0.5)],
      // the piano is scripted too: the blend would average it with the two-arm cell on the other side of the lift
      [teleop.start + teleop.length + STACK_HOLD, world(piano.look)],
      [twoarmGlance, world(replays['twoarm_demo.json'].look)],
      [times[brakeZone.from], null],
    ];
    // The forest (web/woods.js): plants keep off the track and each scene's footprint, and must not hide what the
    // ride shows you: every 0.1 s of the lap, the line from your eye to what the gaze plan looks at then, or (between
    // its windows) to every scene and the runner within GAZE_FAR. The runner is put where they are at that moment.
    const boxes = groups.map((g) => new THREE.Box3().setFromObject(g));
    const centres = boxes.map((b) => b.getCenter(new THREE.Vector3()));
    const chest = runner.person.getObjectByName('chest'), sightlines = [];
    for (let t = 0; t < LAP; t += 0.1) {
      const f = frameAt(uAtTime(t)), e = eye.position;
      const from = f.position.clone().addScaledVector(f.right, e.x).addScaledVector(f.up, e.y).addScaledVector(f.forward, -e.z);
      runner.person.position.copy(trail.getPointAt(runnerDistance(t) / trailLength));
      runner.person.updateMatrixWorld(true);
      const focus = gazePlan.filter(([at]) => at <= t).at(-1)[1];
      const targets = focus ? [focus()] : [...centres, chest.getWorldPosition(new THREE.Vector3())].filter((p) => from.distanceTo(p) < GAZE_FAR);
      for (const to of targets) sightlines.push([from.x, from.y, from.z, to.x, to.y, to.z]);
    }
    const trackPts = samples.filter((_, i) => i % 10 === 0).flatMap((p) => [p.x, p.z]);
    const toBox = (b, x, z) => Math.hypot(Math.max(b.min.x - x, 0, x - b.max.x), Math.max(b.min.z - z, 0, z - b.max.z));
    const toScene = (x, z) => Math.min(...boxes.map((b) => toBox(b, x, z)));
    woods = buildWoods(scene, treesGltf, {
      near: (x, z) => Math.min(nearestDistance(trackPts, x, z), toScene(x, z)),
      // crowns stay 1.1 m from the track's centreline at any height (so nothing pokes through the lift), 1 m off scenes
      allowed: (x, z, radius, top) => nearestDistance(trackPts, x, z) > 1.1 + radius && toScene(x, z) > 1.0 + radius &&
        !blocksSight(sightlines, x, z, radius + 0.3, top),
    }, toon);
    SCENES.forEach((s, i) => captionTargets.push({ id: s.id, object: groups[i] }));
    captionTargets.push({ id: 'runner', object: runner.person }, { id: 'cart', object: cart, precise: true });
    window.__ready = true;
  });

// ---- controls: drag to look; Space pauses; hold → to speed up ----
// URL parameters freeze a moment: ?t=12&paused&yaw=0.5&pitch=-0.2
const params = new URLSearchParams(location.search);
let lapTime = THREE.MathUtils.euclideanModulo(Number(params.get('t') ?? 0), LAP), paused = params.has('paused'), fast = false;
let yaw = Number(params.get('yaw') ?? 0), pitch = Number(params.get('pitch') ?? REST_PITCH);
let dragging = null, lastLook = params.has('yaw') || params.has('pitch') ? Infinity : -Infinity;

const canvas = renderer.domElement;
canvas.style.touchAction = 'none';

// ---- the desk: keys that go down as he types, and a code editor on the monitor showing what he has typed so far ----
const typingStart = times[brakeZone.from] - TYPING_LEAD;
function makeDesk(cell, data, person) {
  const keys = new Map();
  for (const [code] of data.presses) {
    if (keys.has(code)) continue;
    const key = cell.getObjectByName(code);
    key.userData.restY = key.position.y;
    keys.set(code, key);
  }
  const canvas = document.createElement('canvas');
  canvas.width = 1024; canvas.height = 576; // the Screen quad is 16:9
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const screen = cell.getObjectByName('Screen');
  screen.material = new THREE.MeshBasicMaterial({ map: texture, toneMapped: false });
  screen.material.userData.outlineParameters = { visible: false };
  // The typing keeps going while the ride is paused or a caption is open, like the other idle scenes, so it has its own
  // clock; it starts in step with the ride. A typing clip as long as the timeline follows that clock, in step with the
  // keys; a short loop just loops.
  const inStep = Math.abs(person.duration - data.duration) < 0.5;
  if (!inStep) idleMixers.push(person.mixer);
  const clock = THREE.MathUtils.euclideanModulo(lapTime - typingStart, data.duration);
  return { data, keys, canvas, texture, person: inStep ? person : null, clock, shown: '' };
}
function drawEditor(d, typed, cursorOn) {
  const g = d.canvas.getContext('2d'), W = d.canvas.width, H = d.canvas.height, lines = typed.split('\n');
  g.fillStyle = '#1e1e1e'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#2d2d2d'; g.fillRect(0, 0, W, 44);                       // tab bar
  g.fillStyle = '#1e1e1e'; g.fillRect(0, 0, 150, 44);
  g.font = '20px Menlo, Consolas, monospace'; g.textBaseline = 'middle';
  g.fillStyle = '#ffffff'; g.fillText('day.py', 34, 23);
  g.fillStyle = '#3572a5'; g.fillRect(12, 16, 14, 14);                     // a Python file icon
  g.fillStyle = '#007acc'; g.fillRect(0, H - 30, W, 30);                   // status bar
  g.fillStyle = '#ffffff'; g.font = '16px Menlo, Consolas, monospace';
  g.fillText(`Ln ${lines.length}, Col ${lines.at(-1).length + 1}   Spaces: 4   UTF-8   Python`, 16, H - 15);
  g.font = '22px Menlo, Consolas, monospace';
  const lineH = 34, top = 76, left = 70;
  lines.forEach((line, k) => {
    g.fillStyle = '#858585'; g.fillText(String(k + 1).padStart(2), 14, top + k * lineH); // line numbers
    g.fillStyle = '#6a9955'; g.fillText(line, left, top + k * lineH);                    // a comment, in comment green
  });
  if (cursorOn) {
    const k = lines.length - 1;
    g.fillStyle = '#aeafad'; g.fillRect(left + g.measureText(lines[k]).width + 1, top + k * lineH - 13, 2, 26);
  }
  d.texture.needsUpdate = true;
}
function updateDesk(d, dt) {
  const t = d.clock = (d.clock + dt) % d.data.duration;
  for (const key of d.keys.values()) key.position.y = key.userData.restY;
  for (const [code, down, up] of d.data.presses) if (t >= down && t < up) d.keys.get(code).position.y -= KEY_TRAVEL;
  let n = 0;
  while (n < d.data.typed.length && d.data.typed[n][0] <= t) n++;
  const typed = d.data.typed.slice(0, n).map(([, ch]) => ch).join(''), cursorOn = Math.floor(performance.now() / 530) % 2 === 0;
  if (typed + cursorOn !== d.shown) { drawEditor(d, typed, cursorOn); d.shown = typed + cursorOn; } // redraw only on change
  if (d.person) { d.person.action.time = t; d.person.mixer.update(0); }
}

// ---- sound: the piano's recording, positional (heard near the piano), after a tap: browsers only allow audio after a
// gesture. It plays in step with the keys while the ride runs, and is quiet while the ride is stopped or fast-forwarded.
const soundButton = document.getElementById('sound');
let sound = null, soundOn = false, soundStart = 0; // soundStart: the audio clock's time at the passage's t = 0
soundButton.addEventListener('click', () => {
  if (!sound) {
    const listener = new THREE.AudioListener();
    camera.add(listener);
    sound = new THREE.PositionalAudio(listener);
    sound.setDistanceModel('linear');
    sound.setRefDistance(3);
    sound.setMaxDistance(25);
    sound.position.set(0, 1.0, -0.3); // over the keyboard
    piano.group.add(sound);
    new THREE.AudioLoader().load('assets/on_my_way.mp3', (buffer) => sound.setBuffer(buffer));
  }
  soundOn = !soundOn;
  soundButton.textContent = soundOn ? '🔊 Sound on' : '🔈 Tap for sound';
});
function syncSound(t) {
  if (!sound?.buffer) return;
  const running = soundOn && !paused && !fast && (!hovered || hovered.id === 'piano');
  if (!running) { if (sound.isPlaying) sound.stop(); return; }
  const heard = THREE.MathUtils.euclideanModulo(sound.context.currentTime - soundStart, piano.data.duration);
  if (!sound.isPlaying || Math.abs(heard - t) > 0.15) { // start, or catch up after a pause or a dropped frame
    if (sound.isPlaying) sound.stop();
    sound.offset = t;
    sound.setLoop(true);
    sound.play();
    soundStart = sound.context.currentTime - t;
  }
}

// ---- captions: hovering a scene shows its caption and stops the ride; a tap (or click) adds its longer note ----
const card = document.getElementById('caption');
let hovered = null, detail = false, downAt = null;
// While a caption is open the ride and the gaze stop, but the scene under it carries on: it plays on from where the lap
// had it, hoverElapsed seconds further (looping its episode), and snaps back to the lap's pose when the caption closes.
let hoverElapsed = 0;
const onward = (id) => (hovered?.id === id ? hoverElapsed : 0);
const raycaster = new THREE.Raycaster();
function pick(e) { // the caption target under the pointer: nearest box hit (the cart, which you sit in, by its meshes)
  raycaster.setFromCamera(new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1), camera);
  let best = null, bestD = Infinity;
  for (const target of captionTargets) {
    let d = Infinity;
    if (target.precise) d = raycaster.intersectObject(target.object, true)[0]?.distance ?? Infinity;
    else {
      const box = new THREE.Box3().setFromObject(target.object);
      const hit = !box.containsPoint(camera.position) && raycaster.ray.intersectBox(box, new THREE.Vector3());
      if (hit) d = hit.distanceTo(camera.position);
    }
    if (d < bestD) { bestD = d; best = target; }
  }
  return best;
}
function showCaption(target, more = false) {
  if (target?.id !== hovered?.id) hoverElapsed = 0;
  hovered = target;
  detail = more && !!CAPTIONS[target?.id]?.more;
  card.hidden = !target;
  if (!target) return;
  const c = CAPTIONS[target.id];
  card.querySelector('.title').textContent = c.title;
  card.querySelector('.text').textContent = c.text;
  card.querySelector('.more').textContent = detail ? c.more : c.more ? 'Tap for more' : '';
  card.querySelector('.more').classList.toggle('hint', !detail);
}

canvas.addEventListener('pointerdown', (e) => {
  dragging = { x: e.clientX, y: e.clientY };
  downAt = { x: e.clientX, y: e.clientY };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointermove', (e) => {
  if (!dragging) {
    if (e.pointerType === 'mouse') { const t = pick(e); if (t !== hovered) showCaption(t); }
    return;
  }
  yaw += (e.clientX - dragging.x) * 0.004;
  pitch = THREE.MathUtils.clamp(pitch + (e.clientY - dragging.y) * 0.004, -1.2, 1.2);
  dragging = { x: e.clientX, y: e.clientY };
  lastLook = performance.now() / 1000;
});
canvas.addEventListener('pointerup', (e) => {
  dragging = null;
  if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 6) { // a tap, not a drag
    const t = pick(e);
    showCaption(t, t !== null && (t === hovered || e.pointerType === 'mouse'));
  }
  downAt = null;
});
canvas.addEventListener('pointercancel', () => { dragging = null; downAt = null; });
canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') showCaption(null); });
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { paused = !paused; e.preventDefault(); }
  if (e.code === 'ArrowRight') fast = true;
});
window.addEventListener('keyup', (e) => { if (e.code === 'ArrowRight') fast = false; });

// Where the rider looks when left alone, as yaw/pitch relative to the cart: a blend of
// "slightly down the track" and every look target, each weighted by how near it is and
// how far it is from straight ahead (so the head lets go before twisting fully backwards).
function autoGaze() {
  const toCart = cart.quaternion.clone().invert();
  const angles = (dir) => ({ yaw: Math.atan2(-dir.x, -dir.z), pitch: Math.asin(THREE.MathUtils.clamp(dir.y, -1, 1)) });
  const focus = gazePlan.filter(([from]) => from <= lapTime).at(-1)?.[1]; // scripted where the plan says so
  if (focus) return angles(focus().sub(camera.position).applyQuaternion(toCart).normalize());
  const rest = new THREE.Vector3(0, Math.sin(REST_PITCH), -Math.cos(REST_PITCH));
  const sum = new THREE.Vector3();
  let total = 0;
  for (const target of lookTargets) {
    const d = target.getWorldPosition(new THREE.Vector3()).sub(camera.position);
    const dist = d.length();
    const dir = d.applyQuaternion(toCart).divideScalar(dist);
    const angle = Math.acos(THREE.MathUtils.clamp(-dir.z, -1, 1)); // from straight ahead
    const w = (1 - THREE.MathUtils.smoothstep(dist, GAZE_NEAR, GAZE_FAR))
      * (1 - THREE.MathUtils.smoothstep(angle, GAZE_MAX - GAZE_FADE, GAZE_MAX));
    sum.addScaledVector(dir, w);
    total += w;
  }
  const attention = THREE.MathUtils.smoothstep(total, 0, 0.6); // full attention once a scene is fairly close
  return angles(total > 0 ? rest.lerp(sum.divideScalar(total).normalize(), attention).normalize() : rest);
}

const isRobotCell = (o) => { // is o part of the realistic robot cell?
  for (let p = o; p; p = p.parent) if (p === replayGroup('robot_demo.json')) return true;
  return false;
};

// ---- per frame ----
const timer = new THREE.Timer();
renderer.setAnimationLoop((time) => {
  timer.update(time);
  const dt = timer.getDelta();
  if (!paused && !hovered) lapTime = (lapTime + dt * (fast ? 3 : 1)) % LAP; // the ride stops while a caption is open
  if (hovered) hoverElapsed += dt;
  for (const m of idleMixers) m.update(dt);
  woods?.update(dt); // the river flows

  for (const { id, demo, length, nodes, played, belt, person, water } of Object.values(replays)) { // recorded sims on the lap clock (see schedules)
    const seconds = onward(id) ? THREE.MathUtils.euclideanModulo(played(lapTime) + onward(id), length) : played(lapTime), x = seconds * demo.fps, i = Math.min(Math.floor(x), demo.frames - 1), a = x - i, j = Math.min(i + 1, demo.frames - 1);
    const A = demo.poses[i], B = demo.poses[j];
    nodes.forEach((node, b) => {
      const o = b * 7;
      node.position.set(A[o], A[o + 1], A[o + 2]).lerp(new THREE.Vector3(B[o], B[o + 1], B[o + 2]), a);
      node.quaternion.set(A[o + 3], A[o + 4], A[o + 5], A[o + 6]).slerp(new THREE.Quaternion(B[o + 3], B[o + 4], B[o + 5], B[o + 6]), a);
    });
    // The belt runs backwards under the runner: shifting the texture forward by the belt's travel moves
    // its marks towards -x.
    if (belt) belt.offset.x = THREE.MathUtils.euclideanModulo(THREE.MathUtils.lerp(demo.belt[i], demo.belt[j], a) / BELT_TILE, 1);
    if (person) { person.action.time = seconds; person.mixer.update(0); }
    if (water) water(Math.min(x, demo.frames - 1)); // after the bodies are posed: the water follows the vessels
  }

  if (desk) updateDesk(desk, dt);

  if (piano) { // each key is down while its note is held (pivot at the back: rotating about x dips the front)
    const t = (lapTime + onward('piano')) % piano.data.duration;
    for (const key of Object.values(piano.keys)) key.rotation.x = 0;
    for (const [on, off, midi] of piano.data.keys) {
      if (t >= on && t < off) piano.keys[midi].rotation.x = KEY_DIP[BLACK_KEYS.has(midi % 12) ? 'black' : 'white'] * Math.min(1, (t - on) / 0.03);
    }
    const down = piano.data.pedal.find(([a, b]) => t >= a && t < b);
    piano.pedal.rotation.x = down ? PEDAL_PRESS * Math.min(1, (t - down[0]) / PEDAL_RAMP, (down[1] - t) / PEDAL_RAMP) : 0;
    piano.person.action.time = Math.min(t, piano.person.duration);
    piano.person.mixer.update(0);
    syncSound(t);
  }

  if (climber) { // up, rest, down (the ascent in reverse), rest: on its own clock
    const D = climber.duration, cycle = 2 * D + 2 * CLIMB_PAUSE;
    const c = (climber.clock = (climber.clock + dt) % cycle);
    climber.action.time = c < D ? c : c < D + CLIMB_PAUSE ? D : c < 2 * D + CLIMB_PAUSE ? 2 * D + CLIMB_PAUSE - c : 0;
    climber.mixer.update(0);
  }

  if (runner) { // along the trail; the stride phase comes from distance, so feet never slide
    const d = runnerDistance(lapTime + onward('runner')), u = d / trailLength;
    const p = trail.getPointAt(u), t = trail.getTangentAt(u);
    runner.person.position.copy(p);
    runner.person.rotation.y = Math.atan2(-t.x, -t.z); // the avatar faces -Z
    runner.action.time = THREE.MathUtils.euclideanModulo(d / CYCLE_DIST, 1) * runner.duration;
    runner.mixer.update(0);
  }

  if (cart) {
    const f = frameAt(uAtTime(lapTime));
    cart.position.copy(f.position);
    cart.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(f.right, f.up, f.forward.clone().negate()));
    cart.updateMatrixWorld();

    // Look-around: your head turns relative to the cart. 2.5 s after you stop dragging,
    // it follows the automatic gaze again (to whatever is happening nearby).
    eye.getWorldPosition(camera.position);
    // A smoothed follower lags a moving target by (its angular speed) / GAZE_RATE, which is ~20 deg
    // when passing a scene up close; aiming that far ahead along the target's motion cancels it.
    const g = hovered ? null : autoGaze(), wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a)); // the gaze holds while a caption is open
    if (g && gazeLast && dt > 0) {
      const k = 1 - Math.exp(-5 * dt);
      gazeRate.yaw += (wrap(g.yaw - gazeLast.yaw) / dt - gazeRate.yaw) * k;
      gazeRate.pitch += ((g.pitch - gazeLast.pitch) / dt - gazeRate.pitch) * k;
    }
    gazeLast = g;
    if (g && !dragging && performance.now() / 1000 - lastLook > 2.5) {
      const lead = (r) => THREE.MathUtils.clamp(r / GAZE_RATE, -0.5, 0.5);
      const k = 1 - Math.exp(-GAZE_RATE * dt);
      const dy = wrap(g.yaw + lead(gazeRate.yaw) - yaw) * k, dp = (g.pitch + lead(gazeRate.pitch) - pitch) * k; // yaw the short way round
      const cap = Math.min(1, (GAZE_MAX_SPEED * dt) / (Math.hypot(dy, dp) || 1)); // limits the combined turn rate
      yaw += dy * cap;
      pitch += dp * cap;
    }
    camera.quaternion.copy(cart.quaternion).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ')));
    camera.updateMatrixWorld();

    sun.target.position.copy(f.position).addScaledVector(f.forward, 4); // shadow region follows the ride
    sun.position.copy(sun.target.position).add(SUN_OFFSET);
  }

  const view = params.get('view'); // a robot camera instead of the rider: the base D415 or the wrist D405
  if (view === 'realsense') { // (&only: just the robot cell)
    const g = replayGroup('robot_demo.json'), [px, py, pz] = REALSENSE.position, [qx, qy, qz, qw] = REALSENSE.quaternion;
    camera.position.set(px, pz, -py).applyMatrix4(g.matrixWorld); // robot frame Z-up -> Y-up -> world
    // World orientation = group . C . R . F: C turns the Z-up robot frame into Y-up (-90 deg about x), R is the
    // calibrated camera rotation, F flips OpenCV camera axes (y down, z forward) to three.js (y up, looking down -z).
    // (Unlike the robot links, whose mesh data the exporter also turned by C, the camera's own axes are OpenCV's.)
    camera.quaternion.copy(g.quaternion)
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2))
      .multiply(new THREE.Quaternion(qx, qy, qz, qw).normalize())
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI));
    if (params.has('only')) scene.traverse((o) => { if (o.isMesh) o.visible = isRobotCell(o); });
  }
  if (view === 'wrist' && replays['robot_demo.json']) { // the hand node carries the hand frame turned by C, like its mesh: (x, y, z) -> (x, z, -y)
    const press = replays['robot_demo.json'], hand = press.nodes[press.demo.bodies.indexOf('panda_hand')];
    hand.updateWorldMatrix(true, false);
    const [x, y, z] = WRIST.position, local = (v) => v.applyMatrix4(hand.matrixWorld);
    camera.position.copy(local(new THREE.Vector3(x, z, -y)));
    camera.up.set(1, 0, 0).transformDirection(hand.matrixWorld);  // hand +x
    camera.lookAt(local(new THREE.Vector3(x, z + 1, -y)));        // along hand +z
  }
  const sensor = { realsense: REALSENSE.fov, wrist: WRIST.fov }[view];
  if (sensor && (camera.fov !== sensor || camera.aspect !== SENSOR_ASPECT)) {
    camera.fov = sensor; camera.aspect = SENSOR_ASPECT; camera.updateProjectionMatrix();
  }
  if (sensor) { // the sensor's 16:9 frame, letterboxed in black
    const W = window.innerWidth, H = window.innerHeight, w = Math.min(W, H * SENSOR_ASPECT), h = w / SENSOR_ASPECT;
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, W, H);
    renderer.setClearColor('#000');
    renderer.clear();
    renderer.setViewport((W - w) / 2, (H - h) / 2, w, h);
    renderer.setScissor((W - w) / 2, (H - h) / 2, w, h);
    renderer.setScissorTest(true);
  }

  if (hovered) { // the caption card sits above its scene, clamped to the screen
    const box = new THREE.Box3().setFromObject(hovered.object), top = box.getCenter(new THREE.Vector3());
    top.y = box.max.y;
    top.project(camera);
    const half = card.offsetWidth / 2 + 16;
    const x = THREE.MathUtils.clamp((top.x + 1) / 2 * window.innerWidth, half, window.innerWidth - half);
    const y = THREE.MathUtils.clamp((1 - top.y) / 2 * window.innerHeight, 16, window.innerHeight - 140);
    card.style.left = `${x}px`;
    card.style.top = `${y}px`;
  }
  outline.render(scene, camera);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
