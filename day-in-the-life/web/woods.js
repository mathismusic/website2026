// The woods: a forest over the whole ride, a river through it that widens into a pond, and the runner's trail
// loop with plank bridges where it crosses the river. Everything is laid out along curves here; the plant models
// come from blender/scene_woods.py (trees.glb).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { nearestDistance } from './sightlines.js';

export const CYCLE_DIST = 2.98; // metres per run cycle; must match CYCLE_DIST in blender/scene_woods.py

// Plan-view (x, z) control points, world coordinates.
// Westbound along the north straight, beside the coaster. The runner's speed works out to
// (trail length - side-by-side stretch) / (time the cart spends elsewhere), so the size of the
// rest of the loop sets how fast you run.
const TRAIL = [[10, 15.5], [3, 15.5], [-4, 15.5], [-11, 15.5], [-15.5, 18], [-17, 23.5], [-13.5, 29.5], [-5.5, 31],
  [1, 28.5], [7, 31.5], [14, 30], [17, 23.5], [14.5, 18]];
const POND = { x: 1, z: 19.5, rx: 2.5, rz: 1.4 };
// One river: in from beyond the trail in the north-east, through the pond, under the coaster twice (the pace
// stretch and the straight before the lift), ~3 m west of the teleop cell and the climber's boulder, and out beyond
// the crest.
const RIVER = [[13, 50], [11.5, 38], [9.5, 32], [8, 28], [6.5, 24.6], [5, 22.5], [3.2, 20.2], [1, 19.6], [-1.2, 19.5],
  [-3.5, 18], [-4.5, 15.5], [-5.5, 12], [-7, 8], [-9, 4.5], [-10.3, 0], [-10.5, -6], [-9.5, -13], [-7.5, -20],
  [-6.5, -30], [-6, -50]];
export const RIVER_WIDTH = 3;  // m of water; a grassy bank of BANK each side
const BANK = 0.7;
const FLOW = 0.3;              // m/s: the water's gentle drift
// Plant spots: a jittered grid over the whole ride, out to where the fog hides everything.
const FOREST = { x0: -55, x1: 50, z0: -55, z1: 60, step: 2.4 };
const UNDERGROWTH_STEP = 3.2;
// Which plants grow how far (m) from the nearest track or scene: thin near them so the forest frames them, dense
// beyond, tall pines in the backdrop. Variants missing from trees.glb are skipped.
const ZONES = [
  { upTo: 6, keep: 0.8, mix: { Oak: 3, Birch: 3, Pine: 2, Bush: 2 } },
  { upTo: 14, keep: 0.85, mix: { Pine: 3, Oak: 2, Birch: 2, Spruce: 2, TallPine: 1 } },
  { upTo: Infinity, keep: 0.95, mix: { TallPine: 5, Pine: 2, Spruce: 2, Oak: 1 } },
];
const UNDERGROWTH = { keep: 0.35, mix: { Fern: 6, RockA: 2, RockB: 2, Bush: 1 } };

const flat = (pts, closed) => new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(x, 0, z)), closed);
export const trail = flat(TRAIL, true);
trail.arcLengthDivisions = 2000;
export const river = flat(RIVER, false);
river.arcLengthDivisions = 2000;

// A flat strip along a curve; v (uv.y) runs along it in metres, for the river's drifting texture.
function ribbon(curve, width, y, material, samples = 400) {
  const pos = [], uv = [], idx = [], length = curve.getLength();
  for (let i = 0; i <= samples; i++) {
    const p = curve.getPointAt(i / samples), t = curve.getTangentAt(i / samples);
    const side = new THREE.Vector3(-t.z, 0, t.x).normalize().multiplyScalar(width / 2);
    pos.push(p.x + side.x, y, p.z + side.z, p.x - side.x, y, p.z - side.z);
    uv.push(0, (i / samples) * length, 1, (i / samples) * length);
    if (i < samples) idx.push(2 * i, 2 * i + 2, 2 * i + 1, 2 * i + 1, 2 * i + 2, 2 * i + 3); // counter-clockwise from above
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, material);
  mesh.receiveShadow = true;
  return mesh;
}

function ellipse(e, grow, y, material) {
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(1, 48).rotateX(-Math.PI / 2), material);
  mesh.scale.set(e.rx + grow, 1, e.rz + grow);
  mesh.position.set(e.x, y, e.z);
  mesh.receiveShadow = true;
  return mesh;
}

// The water's surface: river blue with a few paler streaks, repeating every 4 m along the river; drifting the
// texture along v makes it flow.
function waterTexture() {
  const c = document.createElement('canvas');
  c.width = 32; c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = '#6fa9c9';
  g.fillRect(0, 0, 32, 128);
  g.fillStyle = '#9ccbe0';
  for (const [x, y, h] of [[4, 10, 18], [19, 40, 26], [9, 78, 14], [24, 98, 20], [14, 120, 10]]) g.fillRect(x, y, 3, h);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 1 / 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// Every place the trail crosses the river (local minima of its distance from the river, within the water).
function crossings(points) {
  const n = 800, d = Array.from({ length: n }, (_, i) => { const p = trail.getPointAt(i / n); return nearestDistance(points, p.x, p.z); });
  return d.flatMap((v, i) => (v < RIVER_WIDTH / 2 && v <= d[(i + n - 1) % n] && v < d[(i + 1) % n] ? [i / n] : []));
}

function bridge(u, toon) {
  const group = new THREE.Group();
  const p = trail.getPointAt(u), t = trail.getTangentAt(u);
  group.position.set(p.x, 0, p.z);
  group.rotation.y = Math.atan2(t.x, t.z); // local +Z along the trail
  const span = RIVER_WIDTH + 2 * BANK + 0.6, planks = Math.round(span / 0.185);
  const plank = new THREE.BoxGeometry(1.3, 0.04, 0.15);
  for (let i = 0; i < planks; i++) {
    const m = new THREE.Mesh(plank, toon(i % 3 ? '#a27a52' : '#94704b'));
    m.position.set((i % 2) * 0.02, 0.03, -span / 2 + 0.09 + i * 0.185); // top at 0.05, 4 cm above the water
    m.castShadow = m.receiveShadow = true;
    group.add(m);
  }
  for (const x of [-0.7, 0.7]) {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.08, span), toon('#7a5a3c'));
    beam.position.set(x, 0.045, 0);
    beam.castShadow = true;
    group.add(beam);
  }
  return group;
}

// Small seeded PRNG so the forest is the same on every load.
function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let r = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

// Plants on a jittered grid (trees.glb nodes named <Variant>_<part>), merged into one mesh per material so the
// forest costs a few draw calls. `allowed(x, z, radius, top)` says whether a plant reaching `radius` sideways and
// `top` high may stand there; `near(x, z)` is the distance to the nearest track or scene, which picks the zone.
function forest(treesGltf, near, allowed, toon) {
  const variants = {}, size = {};
  treesGltf.scene.updateMatrixWorld(true);
  treesGltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    (variants[o.name.split('_')[0]] ??= []).push(o);
  });
  for (const [name, parts] of Object.entries(variants)) { // each variant's height and reach, from its geometry
    const b = new THREE.Box3();
    for (const part of parts) b.expandByObject(part);
    size[name] = { top: b.max.y, radius: Math.max(b.max.x, -b.min.x, b.max.z, -b.min.z) };
  }
  const rand = mulberry32(7), byColor = {}, m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  const pick = (mix) => {
    const names = Object.keys(mix).filter((n) => variants[n]);
    let r = rand() * names.reduce((sum, n) => sum + mix[n], 0);
    return names.find((n) => (r -= mix[n]) < 0) ?? names.at(-1);
  };
  const count = {};
  const place = (variant, x, z) => {
    const scale = 0.8 + 0.5 * rand(), angle = rand() * 2 * Math.PI;
    if (!allowed(x, z, size[variant].radius * scale, size[variant].top * scale)) return;
    m.compose(new THREE.Vector3(x, 0, z), q.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, angle), s.setScalar(scale));
    for (const part of variants[variant]) {
      const key = part.material.color.getHexString();
      (byColor[key] ??= []).push(part.geometry.clone().applyMatrix4(new THREE.Matrix4().multiplyMatrices(m, part.matrixWorld)));
    }
    count[variant] = (count[variant] ?? 0) + 1;
  };
  const grid = (step, each) => {
    for (let x = FOREST.x0; x < FOREST.x1; x += step) for (let z = FOREST.z0; z < FOREST.z1; z += step) each(x + rand() * step, z + rand() * step);
  };
  grid(FOREST.step, (x, z) => {
    const zone = ZONES.find((zn) => near(x, z) < zn.upTo);
    if (rand() < zone.keep) place(pick(zone.mix), x, z);
  });
  grid(UNDERGROWTH_STEP, (x, z) => { if (rand() < UNDERGROWTH.keep) place(pick(UNDERGROWTH.mix), x, z); });

  const group = new THREE.Group();
  for (const [hex, geos] of Object.entries(byColor)) {
    const mesh = new THREE.Mesh(mergeGeometries(geos), toon(`#${hex}`));
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return { group, count };
}

// Builds the woods into `scene` and returns update(dt), which makes the river flow. `rules.near(x, z)` is the
// distance to the nearest track or scene; `rules.allowed(x, z, radius, top)` is false on the track, in a scene or in
// front of something the ride shows you (main.js); the trail and the water are kept clear here.
export function buildWoods(scene, treesGltf, rules, toon) {
  // Water over bank over ground, a few millimetres apart plus a small depth offset, so they don't z-fight from afar
  // (kept small: a larger one pulls the water over the bridges' planks).
  const water = new THREE.MeshBasicMaterial({ map: waterTexture(), toneMapped: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 });
  const bank = Object.assign(toon('#8fa76a'), { polygonOffset: true, polygonOffsetFactor: -0.5, polygonOffsetUnits: -1 });
  scene.add(ribbon(river, RIVER_WIDTH + 2 * BANK, 0.008, bank), ribbon(river, RIVER_WIDTH, 0.010, water));
  scene.add(ellipse(POND, 0.6, 0.009, bank), ellipse(POND, 0, 0.011, water));
  scene.add(ribbon(trail, 1.1, 0.006, toon('#c9a46e')));

  const trailPts = trail.getSpacedPoints(400).flatMap((p) => [p.x, p.z]);
  const riverPts = river.getSpacedPoints(1000).flatMap((p) => [p.x, p.z]);
  for (const u of crossings(riverPts)) scene.add(bridge(u, toon));
  const inPond = (x, z) => ((x - POND.x) / (POND.rx + 1.2)) ** 2 + ((z - POND.z) / (POND.rz + 1.2)) ** 2 < 1;
  const { group, count } = forest(treesGltf, rules.near, (x, z, radius, top) =>
    nearestDistance(trailPts, x, z) > 0.8 + radius && nearestDistance(riverPts, x, z) > RIVER_WIDTH / 2 + 0.3 + radius &&
    !inPond(x, z) && rules.allowed(x, z, radius, top), toon);
  scene.add(group);
  return { count, update: (dt) => { water.map.offset.y -= (FLOW * dt) / 4; } };
}
