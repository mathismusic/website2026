// The woods: a trail loop, a pond feeding two streams, plank bridges where they cross,
// and scattered trees. Everything is laid out along curves here; the tree models come
// from blender/scene_woods.py (trees.glb).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export const CYCLE_DIST = 1.95; // metres per run cycle; must match CYCLE_DIST in blender/scene_woods.py

// Plan-view (x, z) control points, world coordinates.
// Westbound along the north straight, beside the coaster. The runner's speed works out to
// (trail length - side-by-side stretch) / (time the cart spends elsewhere), so the size of the
// rest of the loop sets how fast you run.
const TRAIL = [[10, 15.5], [3, 15.5], [-4, 15.5], [-11, 15.5], [-15, 18], [-16, 23], [-12, 27.5], [-5, 29],
  [1, 26.5], [7, 29.5], [13, 28], [16, 23], [14.5, 18]];
const POND = { x: 1, z: 19.5, rx: 2.5, rz: 1.4 };
const STREAMS = [
  [[-1.2, 19.5], [-3.5, 18], [-4.5, 15.5], [-5.5, 12], [-7, 8], [-9, 4.5]],
  [[3.2, 20.2], [5, 22.5], [6.5, 24.6], [8, 28], [9.5, 32]],
];
const FLOOR = { x: 0, z: 22, rx: 21, rz: 13 };

const flat = (pts, closed) => new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(x, 0, z)), closed);
export const trail = flat(TRAIL, true);
trail.arcLengthDivisions = 2000;

function ribbon(curve, width, y, color, toon, samples = 300) {
  const pos = [], idx = [];
  for (let i = 0; i <= samples; i++) {
    const p = curve.getPointAt(i / samples), t = curve.getTangentAt(i / samples);
    const side = new THREE.Vector3(-t.z, 0, t.x).normalize().multiplyScalar(width / 2);
    pos.push(p.x + side.x, y, p.z + side.z, p.x - side.x, y, p.z - side.z);
    if (i < samples) idx.push(2 * i, 2 * i + 2, 2 * i + 1, 2 * i + 1, 2 * i + 2, 2 * i + 3); // counter-clockwise from above
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, toon(color));
  mesh.receiveShadow = true;
  return mesh;
}

function ellipse(e, grow, y, color, toon) {
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(1, 48).rotateX(-Math.PI / 2), toon(color));
  mesh.scale.set(e.rx + grow, 1, e.rz + grow);
  mesh.position.set(e.x, y, e.z);
  mesh.receiveShadow = true;
  return mesh;
}

// Closest approach between two curves (by dense sampling): where a stream crosses the trail.
function crossing(a, b, n = 600) {
  const pa = a.getSpacedPoints(n), pb = b.getSpacedPoints(n);
  let best = { d: Infinity };
  pa.forEach((p, i) => pb.forEach((q) => { const d = p.distanceTo(q); if (d < best.d) best = { d, u: i / n }; }));
  return best.u;
}

function bridge(u, toon) {
  const group = new THREE.Group();
  const p = trail.getPointAt(u), t = trail.getTangentAt(u);
  group.position.set(p.x, 0, p.z);
  group.rotation.y = Math.atan2(t.x, t.z); // local +Z along the trail
  const plank = new THREE.BoxGeometry(1.1, 0.04, 0.15);
  for (let i = 0; i < 15; i++) {
    const m = new THREE.Mesh(plank, toon(i % 3 ? '#a27a52' : '#94704b'));
    m.position.set((i % 2) * 0.02, 0.012, -1.3 + i * 0.185); // top at 0.032, below the runner's toes (0.04)
    m.castShadow = m.receiveShadow = true;
    group.add(m);
  }
  for (const x of [-0.6, 0.6]) {
    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.08, 2.9), toon('#7a5a3c'));
    beam.position.set(x, 0.03, 0);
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

// Scatter tree variants (trees.glb nodes named <Variant>_<part>) away from the trail, water and
// coaster, then merge all copies into one mesh per material so the forest costs a few draw calls.
function forest(treesGltf, avoid, toon) {
  const variants = {};
  treesGltf.scene.updateMatrixWorld(true);
  treesGltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    (variants[o.name.split('_')[0]] ??= []).push(o);
  });
  const names = Object.keys(variants), rand = mulberry32(7), byColor = {};
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  let placed = 0;
  for (let i = 0; i < 400; i++) {
    const a = rand() * 2 * Math.PI, r = Math.sqrt(rand());
    const p = new THREE.Vector3(FLOOR.x + FLOOR.rx * 0.95 * r * Math.cos(a), 0, FLOOR.z + FLOOR.rz * 0.95 * r * Math.sin(a));
    if (avoid(p)) continue;
    const variant = names[Math.floor(rand() * names.length)];
    q.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, rand() * 2 * Math.PI);
    s.setScalar(0.8 + 0.6 * rand());
    m.compose(p, q, s);
    for (const part of variants[variant]) {
      const key = part.material.color.getHexString();
      (byColor[key] ??= []).push(part.geometry.clone().applyMatrix4(new THREE.Matrix4().multiplyMatrices(m, part.matrixWorld)));
    }
    placed++;
  }
  const group = new THREE.Group();
  for (const [hex, geos] of Object.entries(byColor)) {
    const mesh = new THREE.Mesh(mergeGeometries(geos), toon(`#${hex}`));
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  }
  return { group, placed };
}

// Builds the woods into `scene`. `blocked(p)` is true where trees must not go (coaster, scenes).
export function buildWoods(scene, treesGltf, blocked, toon) {
  const streams = STREAMS.map((s) => flat(s, false));
  scene.add(ellipse(FLOOR, 0, 0.003, '#b5c48a', toon));
  scene.add(ribbon(trail, 1.1, 0.006, '#c9a46e', toon));
  for (const s of streams) {
    scene.add(ribbon(s, 1.9, 0.008, '#8fa76a', toon), ribbon(s, 1.3, 0.010, '#7fb6d6', toon));
    scene.add(bridge(crossing(trail, s), toon));
  }
  scene.add(ellipse(POND, 0.4, 0.008, '#8fa76a', toon), ellipse(POND, 0, 0.010, '#7fb6d6', toon));

  const trailPts = trail.getSpacedPoints(400), streamPts = streams.flatMap((s) => s.getSpacedPoints(200));
  const nearest = (pts, p) => Math.min(...pts.map((q) => Math.hypot(q.x - p.x, q.z - p.z)));
  const inPond = (p) => ((p.x - POND.x) / (POND.rx + 1.2)) ** 2 + ((p.z - POND.z) / (POND.rz + 1.2)) ** 2 < 1;
  const { group, placed } = forest(treesGltf,
    (p) => nearest(trailPts, p) < 1.8 || nearest(streamPts, p) < 1.6 || inPond(p) || blocked(p), toon);
  scene.add(group);
  return { treesPlaced: placed };
}
