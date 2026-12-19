import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OutlineEffect } from 'three/addons/effects/OutlineEffect.js';
import { buildWoods, trail, CYCLE_DIST } from './woods.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { simulateRide } from './ride.js';
import { oncePerLap, backToBack } from './replay.js';

// Each scene's GLB has its origin at the scene centre (Y-up, character facing -Z).
// Yaw each scene so the side you see from the track faces the sun (SUN_OFFSET points +X, -Z).
// `look` is the bone the rider's gaze is drawn to.
const SCENES = [
  { file: 'desk.glb', clip: 'typing', look: 'head', position: [0, 0, 0], yaw: 0 },
  { file: 'boulder.glb', clip: 'ascent', look: 'chest', pingPong: true, position: [-5, 0, -6], yaw: Math.PI / 2 },
  // On the pond's north bank, head pointing the way the cart goes, right side (mug, page hand) toward the track.
  { file: 'reading.glb', clip: 'reading', look: 'head', position: [1.5, 0, 16.9], yaw: Math.PI / 2 },
  // The FinrayCubeStack cell (realistic materials), replaying a recorded teleop demo, in its own spot
  // at the forest edge beside the slow descent after the desk (the cart passes ~1.7 m from the cell's
  // bounding box at ~7 km/h). Raised by the bench height (must match BENCH_HEIGHT in
  // blender/scene_robot.py); yaw lines the robot's +x (towards the table) up with the track, so riders
  // see the arm reach side-on, from the sunlit side.
  { file: 'robot.glb', replay: 'robot_demo.json', look: 'panda_hand', realistic: true, position: [0.4, 0.615, 7.1], yaw: -0.962 },
  // IsaacGym's humanoid policy sprinting on a treadmill, west of the curve after the woods (the cart coasts
  // it at ~2.5 m/s). Raised by BELT_TOP in blender/scene_humanoid.py; yaw = pi/2 points its run (+x) the way
  // the cart goes (-z), so you see it side-on from the sunlit east.
  { file: 'humanoid.glb', replay: 'humanoid_run.json', look: 'torso', realistic: true, position: [-17.5, 0.14, 8.0], yaw: Math.PI / 2 },
  // You teleoperating a second FinrayCubeStack cell in a Quest 3, replaying a recorded teleop demo: hand
  // tracking, your right wrist drives the gripper 1:1 and a fist closes it (blender/scene_teleop.py). West of
  // the lift's foot, robot reaching -z, you on its far side; same bench height as the policy's cell.
  { file: 'robot.glb', replay: 'teleop_demo.json', clip: 'teleop', headset: true, look: 'panda_hand', realistic: true, position: [-5.2, 0.615, 1.3], yaw: Math.PI / 2 },
];
const GLANCE = 2.5;        // s either side of passing the runner (and after passing the humanoid) that the gaze leaves the robot
const STACK_HOLD = 0.5;    // s the gaze stays on the policy's finished stack before it is free for the teleop cell
const BELT_TILE = 1.2;     // m of belt per texture repeat; must match TILE in blender/scene_humanoid.py
// The side RealSense, from the hand-eye calibration (~/calib.txt on everglades, Tsai-Lenz): the camera's
// pose in the robot base frame (Z-up), OpenCV camera axes (+z forward, +y down). D455 colour: 65 deg vertical FOV.
const REALSENSE = { position: [0.8517, 0.3399, 0.4785], quaternion: [-0.3653, -0.8122, 0.4249, 0.1624], fov: 65 };
// Closed track (x, y = rail-top height, z), a Catmull-Rom spline through each point. `zone` applies
// from that point to the next (consecutive points with the same zone form one zone): brake (slow
// past the desk), pace (a tyre-drive booster holding the runner's speed), lift (chain hill).
const TRACK = [
  { p: [2.6, 1.2, -3.0], zone: 'brake' }, { p: [2.6, 1.2, 3.0] },
  // After a brake the car can only coast downhill (at 1.8 m/s it climbs ~0.17 m), so from the desk
  // through the woods to the lift the track gently descends.
  { p: [5.0, 1.05, 7.0] }, { p: [9.0, 0.95, 10.5] },
  { p: [7.0, 0.9, 12.8], zone: 'pace' }, { p: [0.5, 0.9, 12.8], zone: 'pace' }, { p: [-6.0, 0.9, 12.8], zone: 'pace' },
  { p: [-12.0, 0.9, 12.8] }, { p: [-14.0, 0.8, 9.5] }, { p: [-10.5, 0.8, 4.0] },
  { p: [-2.6, 0.9, 4.0], zone: 'lift' }, { p: [-2.6, 3.0, -6.0], zone: 'lift' },
  { p: [-2.3, 7.0, -12.5], zone: 'lift' }, // the chain carries the car right over the crest
  // The drop pulls out over a long curve: vertical G ~ 1 + v^2/(g R), so R must stay above ~4.5 m at 38 km/h.
  { p: [-0.5, 7.3, -13.8] }, { p: [2.6, 5.0, -13.6] }, { p: [5.2, 2.6, -11.0], zone: 'brake' },
  { p: [4.8, 1.5, -7.0], zone: 'brake' }, // braking from the bottom of the drop: ~11 m to slow from 38 km/h
];
const V_LIFT = 1.8;        // chain-lift speed, m/s: slow, so you watch the teleop cell at its foot and then the climber
const V_BRAKE = 1.8;       // speed past the desk
const BRAKE_DECEL = 5;     // m/s^2 (~0.5 g), magnetic brakes
const BOOSTER_ACCEL = 2;   // m/s^2, tyre drive in the woods
const LIFT_ACCEL = 1.5;    // m/s^2, how hard the chain picks up a car that arrives slower than it
const BANK_MAX = 1.05;     // rad (60 deg)
const RAIL_HALF_GAUGE = 0.40; // must match RAIL_X in blender/scene_cart.py
const REST_PITCH = -0.2;      // look slightly down by default, so the cart and the track ahead are in view
const CLIMB_PAUSE = 2;        // seconds the climber rests at the top and at the bottom
const RUNNER_LEAD = 0.8;      // metres the runner is ahead of you at the middle of the pace stretch
const GAZE_NEAR = 4, GAZE_FAR = 11;  // a scene fully holds your gaze within 4 m, none beyond 11 m
const GAZE_MAX = 2.1, GAZE_FADE = 0.35; // and lets go between 100 and 120 degrees from straight ahead
const GAZE_RATE = 2;                    // 1/s: how quickly the head turns to follow (spring-like)
const GAZE_MAX_SPEED = 2;               // rad/s (~115 deg/s), a brisk head turn; avoids whip-pans

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.toneMapping = THREE.NeutralToneMapping; // camera-like response for the realistic robot cell; toon materials opt out
document.body.appendChild(renderer.domElement);
const outline = new OutlineEffect(renderer, { defaultThickness: 0.004 });

const scene = new THREE.Scene();
scene.background = new THREE.Color('#f3ead8');
scene.fog = new THREE.Fog('#f3ead8', 25, 90); // fades the far ground into the sky
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.02, 120);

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

const ground = new THREE.Mesh(new THREE.CircleGeometry(150, 64).rotateX(-Math.PI / 2), toon('#efe6cf'));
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
  ...{ lift: { kind: 'lift', speed: V_LIFT, maxAccel: LIFT_ACCEL },
    brake: { kind: 'brake', speed: V_BRAKE, maxAccel: BRAKE_DECEL },
    pace: { kind: 'booster', speed: vRun, maxAccel: BOOSTER_ACCEL } }[z.kind],
}));
// Start the simulation mid-lift, where the chain fixes the speed, so the lap closes on itself.
const liftZone = zones.find((z) => z.kind === 'lift');
const midLift = (liftZone.from + Math.round(((liftZone.to - liftZone.from + N) % N) / 2)) % N;
const rideWith = (vRun, bank) => simulateRide({
  ds, y: samples.map((p) => p.y), tangent: tangents, curvature, zones: drives(vRun), bank,
  params: { start: midLift, v0: V_LIFT },
});

// The runner must run trail-length / lap-time so you meet every lap, but the lap time depends
// on the runner's speed (the woods booster holds the cart to it). Solve v = L_trail / T(v) by
// bisection: the woods are only part of the lap, so v - L_trail / T(v) rises with v (one root).
const trailLength = trail.getLength();
let lo = 1, hi = 6;
for (let k = 0; k < 50; k++) {
  const mid = (lo + hi) / 2;
  if (mid > trailLength / rideWith(mid).lap) hi = mid; else lo = mid;
}
const vRun = (lo + hi) / 2;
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
  const ties = Math.floor(L / 0.7);
  for (let i = 0; i < ties; i++) {
    const f = frameAt(i / ties);
    const t = new THREE.Mesh(tie, toon('#8a8580'));
    t.position.copy(f.position).addScaledVector(f.up, -0.1);
    t.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(f.right, f.up, f.forward.clone().negate()));
    scene.add(t);
    if (i % 5 === 0) { // a support post every ~3.5 m, from the spine down to the ground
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

// Runner: same speed as the cart in the woods, and placed so that halfway along the pace
// stretch they are RUNNER_LEAD ahead of the cart's nearest trail point.
const pace = zones.find((z) => z.kind === 'pace');
const paceMid = Math.round((pace.from + pace.to) / 2);
const trailU = (p) => { // arc-length fraction of the trail point nearest p (plan view)
  let best = 0, bestD = Infinity;
  for (let i = 0; i <= 1000; i++) { const q = trail.getPointAt(i / 1000), d = Math.hypot(q.x - p.x, q.z - p.z); if (d < bestD) { bestD = d; best = i / 1000; } }
  return best;
};
const runnerStart = trailU(samples[paceMid]) * trailLength + RUNNER_LEAD - vRun * times[paceMid];
const runnerDistance = (t) => THREE.MathUtils.euclideanModulo(runnerStart + vRun * t, trailLength);

// The robot loop: from leaving the desk's brake to the foot of the lift, the track circles the robot
// cell. The policy replay is timed to play inside it, and the gaze stays on the robot, except while you pass
// the runner and from then until you are past the humanoid (the robot is behind you there).
const brakeZone = zones.find((z) => z.kind === 'brake');
const robotLoop = { from: times[brakeZone.to], to: times[liftZone.from] };
const inRobotLoop = (t) => t >= robotLoop.from && t <= robotLoop.to;
const replayGroup = (replay) => groups[SCENES.findIndex((s) => s.replay === replay)];
const passTime = (replay) => times[nearestSample(replayGroup(replay).position)]; // lap time of your closest approach
const humanoidPass = passTime('humanoid_run.json');
const humanoidGlance = times[paceMid] + GLANCE; // when the gaze turns from the runner to the humanoid

// When each recording starts on the lap clock, and how it plays (web/replay.js).
const schedules = {
  // The policy: centred in the robot loop, holds the stack, and resets while you are on the lift, with the
  // cell far behind you.
  'robot_demo.json': (length) => {
    const start = robotLoop.from + Math.max(0, (robotLoop.to - robotLoop.from - length) / 2);
    return { start, played: oncePerLap(start, times[midLift], length, LAP) };
  },
  // The humanoid: episodes back to back as the sim runs them (each reset respawns it in the air), the first
  // as your gaze turns to it; the resets fall while you are far away.
  'humanoid_run.json': (length) => ({ start: humanoidGlance, played: backToBack(humanoidGlance, length, LAP) }),
  // The teleop demo: starts as the gaze leaves the policy's finished stack (so its grasp is not missed; the
  // policy's cell is earlier in SCENES, so it is scheduled already); resets at the crest, far behind you.
  'teleop_demo.json': (length) => {
    const policy = replays['robot_demo.json'], start = policy.start + policy.length + STACK_HOLD;
    return { start, played: oncePerLap(start, times[liftZone.to], length, LAP) };
  },
};

// ---- loading ----
const loader = new GLTFLoader();
const idleMixers = [];
let cart, eye, climber, runner;
const replays = {}; // by recording: { demo, length, look, nodes, start, played(t), belt?, person? (the avatar on the same clock) }
const lookTargets = []; // bones the automatic gaze is drawn to
let gazeLast = null, gazeRate = { yaw: 0, pitch: 0 }; // the auto gaze's own angular velocity (smoothed)

function prepare(gltf, realistic = false) {
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (realistic) o.material.userData.outlineParameters = { visible: false }; // keep its own PBR material, no ink lines
    else o.material = toToon(o.material);
    o.castShadow = o.name !== 'Rug';
    o.receiveShadow = true;
  });
  return gltf;
}

function playClip(avatar, parent, name, headset = false) {
  const person = avatar.scene.clone(); // every scene shows its own copy of the one avatar
  person.getObjectByName('Headset').visible = headset;
  parent.add(person);
  const mixer = new THREE.AnimationMixer(person);
  const clip = THREE.AnimationClip.findByName(avatar.animations, name);
  return { person, mixer, action: mixer.clipAction(clip).play(), duration: clip.duration };
}

const files = [...new Set(SCENES.map((s) => s.file))]; // robot.glb serves two cells: load it once, clone per cell
const recordings = SCENES.filter((s) => s.replay).map((s) => fetch(`assets/${s.replay}`).then((r) => r.json()));
Promise.all([...['avatar.glb', 'cart.glb', 'trees.glb', ...files].map((f) => loader.loadAsync(`assets/${f}`)), ...recordings])
  .then(([avatar, cartGltf, treesGltf, ...rest]) => {
    const props = Object.fromEntries(files.map((f, k) => [f, prepare(rest[k], SCENES.find((s) => s.file === f).realistic)]));
    const demos = rest.slice(files.length);
    prepare(avatar);
    cart = prepare(cartGltf).scene;
    eye = cart.getObjectByName('Eye');
    scene.add(cart);
    SCENES.forEach((s, i) => {
      const cell = props[s.file].scene.clone();
      groups[i].add(cell);
      if (s.replay) { // a recorded simulation: each body's pose per frame
        const demo = demos.shift(), length = (demo.frames - 1) / demo.fps;
        const r = replays[s.replay] = {
          demo, length, look: cell.getObjectByName(s.look), nodes: demo.bodies.map((b) => cell.getObjectByName(b)),
          ...schedules[s.replay](length), belt: demo.belt && cell.getObjectByName('Belt').material.map,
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
      const p = playClip(avatar, groups[i], s.clip);
      lookTargets.push(p.person.getObjectByName(s.look));
      if (s.pingPong) climber = { ...p, clock: 0 };
      else idleMixers.push(p.mixer);
    });
    const trackPts = samples.filter((_, i) => i % 10 === 0);
    const near = (pts, p, r) => pts.some((q) => Math.hypot(q.x - p.x, q.z - p.z) < r);
    const scenePts = groups.map((g) => g.position);
    buildWoods(scene, treesGltf, (p) => near(trackPts, p, 2.6) || near(scenePts, p, 2.5), toon);
    runner = playClip(avatar, scene, 'run');
    lookTargets.push(runner.person.getObjectByName('chest'));
    window.__ready = true;
  });

// ---- controls: drag to look; Space pauses; hold → to speed up ----
// URL parameters freeze a moment: ?t=12&paused&yaw=0.5&pitch=-0.2
const params = new URLSearchParams(location.search);
let lapTime = Number(params.get('t') ?? 0), paused = params.has('paused'), fast = false;
let yaw = Number(params.get('yaw') ?? 0), pitch = Number(params.get('pitch') ?? REST_PITCH);
let dragging = null, lastLook = params.has('yaw') || params.has('pitch') ? Infinity : -Infinity;

const canvas = renderer.domElement;
canvas.style.touchAction = 'none';
canvas.addEventListener('pointerdown', (e) => { dragging = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  yaw += (e.clientX - dragging.x) * 0.004;
  pitch = THREE.MathUtils.clamp(pitch + (e.clientY - dragging.y) * 0.004, -1.2, 1.2);
  dragging = { x: e.clientX, y: e.clientY };
  lastLook = performance.now() / 1000;
});
const endDrag = () => { dragging = null; };
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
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
  const policy = replays['robot_demo.json'];
  if (policy && inRobotLoop(lapTime)) { // scripted, in order: robot, runner, humanoid, robot, then (replay done) the blend
    const plan = [[robotLoop.from, policy.look], [times[paceMid] - GLANCE, runner.person.getObjectByName('chest')],
      [humanoidGlance, replays['humanoid_run.json'].look], [humanoidPass + GLANCE, policy.look], [policy.start + policy.length + STACK_HOLD, null]];
    const focus = plan.filter(([from]) => from <= lapTime).at(-1)[1];
    if (focus) return angles(focus.getWorldPosition(new THREE.Vector3()).sub(camera.position).applyQuaternion(toCart).normalize());
  }
  const teleop = replays['teleop_demo.json']; // scripted while the demo plays: between the gripper and your hand driving it
  if (teleop && THREE.MathUtils.euclideanModulo(lapTime - teleop.start, LAP) <= teleop.length + STACK_HOLD) {
    const hand = teleop.person.person.getObjectByName('rightHand').getWorldPosition(new THREE.Vector3());
    return angles(teleop.look.getWorldPosition(new THREE.Vector3()).add(hand).multiplyScalar(0.5).sub(camera.position).applyQuaternion(toCart).normalize());
  }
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
  if (!paused) lapTime = (lapTime + dt * (fast ? 3 : 1)) % LAP;
  for (const m of idleMixers) m.update(dt);

  for (const { demo, nodes, played, belt, person } of Object.values(replays)) { // recorded sims on the lap clock (see schedules)
    const seconds = played(lapTime), x = seconds * demo.fps, i = Math.min(Math.floor(x), demo.frames - 1), a = x - i, j = Math.min(i + 1, demo.frames - 1);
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
  }

  if (climber) { // up, rest, down (the ascent in reverse), rest: on its own clock
    const D = climber.duration, cycle = 2 * D + 2 * CLIMB_PAUSE;
    const c = (climber.clock = (climber.clock + dt) % cycle);
    climber.action.time = c < D ? c : c < D + CLIMB_PAUSE ? D : c < 2 * D + CLIMB_PAUSE ? 2 * D + CLIMB_PAUSE - c : 0;
    climber.mixer.update(0);
  }

  if (runner) { // along the trail; the stride phase comes from distance, so feet never slide
    const d = runnerDistance(lapTime), u = d / trailLength;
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
    const g = autoGaze(), wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
    if (gazeLast && dt > 0) {
      const k = 1 - Math.exp(-5 * dt);
      gazeRate.yaw += (wrap(g.yaw - gazeLast.yaw) / dt - gazeRate.yaw) * k;
      gazeRate.pitch += ((g.pitch - gazeLast.pitch) / dt - gazeRate.pitch) * k;
    }
    gazeLast = g;
    if (!dragging && performance.now() / 1000 - lastLook > 2.5) {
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

  if (params.get('view') === 'realsense') { // the calibrated side camera instead of the rider (&only: just the robot cell)
    const g = replayGroup('robot_demo.json'), [px, py, pz] = REALSENSE.position, [qx, qy, qz, qw] = REALSENSE.quaternion;
    camera.position.set(px, pz, -py).applyMatrix4(g.matrixWorld); // robot frame Z-up -> Y-up -> world
    // World orientation = group . C . R . F: C turns the Z-up robot frame into Y-up (-90 deg about x), R is the
    // calibrated camera rotation, F flips OpenCV camera axes (y down, z forward) to three.js (y up, looking down -z).
    // (Unlike the robot links, whose mesh data the exporter also turned by C, the camera's own axes are OpenCV's.)
    camera.quaternion.copy(g.quaternion)
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2))
      .multiply(new THREE.Quaternion(qx, qy, qz, qw).normalize())
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI));
    if (camera.fov !== REALSENSE.fov) { camera.fov = REALSENSE.fov; camera.updateProjectionMatrix(); }
    if (params.has('only')) scene.traverse((o) => { if (o.isMesh) o.visible = isRobotCell(o); });
  }
  outline.render(scene, camera);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
