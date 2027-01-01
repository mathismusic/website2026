// The woods: scanned trees and undergrowth over a gently humped forest floor, a river that widens into a pond, and the
// runner's dirt trail with plank bridges over the water. Everything is laid out along curves here; the models come from
// tools/nature/ (assets/nature), the ground's shape from ground.js, the drawing of plants from scatter.js.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { nearestTo } from './sightlines.js';
import { createSpecies, tick, tiled } from './scatter.js';
import { height, noise, CHANNEL, WATER_LEVEL } from './ground.js';

export const CYCLE_DIST = 2.98; // metres per run cycle; must match CYCLE_DIST in blender/scene_woods.py

// Plan-view (x, z) control points, world coordinates.
// Westbound along the north straight, beside the coaster. The runner keeps a 6-minute mile and laps it twice per ride
// lap (main.js), so its length sets the ride's.
const TRAIL = [[10, 15.5], [3, 15.5], [-4, 15.5], [-11, 15.5], [-16, 18], [-18, 27.2], [-15, 37.4], [-6.5, 41], [1, 38],
  [7.5, 41], [15, 37.9], [18, 27.7], [15, 18]];
const POND = { x: 1, z: 19.5, rx: 2.5, rz: 1.4 };
// One river: in from beyond the trail in the north-east, through the pond, under the coaster twice (the corkscrew
// and the straight before the lift), ~3 m west of the teleop cell and the piano, and out beyond the crest.
const RIVER = [[13, 50], [11.5, 38], [9.5, 32], [8, 28], [6.5, 24.6], [5, 22.5], [3.2, 20.2], [1, 19.6], [-1.2, 19.5],
  [-3.5, 18], [-4.5, 15.5], [-5.5, 12], [-7, 8], [-9, 4.5], [-10.3, 0], [-10.5, -6], [-9.5, -13], [-7.5, -20],
  [-6.5, -30], [-6, -50]];
const FLOW = 0.35;              // m/s: the water's gentle drift
const TRAIL_HALF = 0.62;        // m
const MAP = { from: -75, size: 150, cells: 640 }; // the plan-view map of the river, trail and shade that ground and water are shaded from
const REACH = 4;                // m from the river and the trail that the map records

// Trees on jittered grids: `step` m apart, by distance (m) to the nearest track or scene; `mix` weighs the species.
// Smaller trees near the ride let the light in; tall ones close the view beyond.
const FOREST = [
  { upTo: 5, step: 2.9, keep: 0.62, mix: { leafS: 4, sapc: 3, sapa: 2, firB: 2, pineA: 2 } },
  { upTo: 13, step: 2.9, keep: 0.72, mix: { firB: 3, sapa: 3, leafS: 3, pineA: 3, firA: 2, leafL: 2, sapc: 1 } },
  { upTo: Infinity, step: 2.9, keep: 0.9, mix: { firA: 4, pineA: 4, firB: 3, leafL: 1.4, sapa: 4, sapc: 3 } },
];
const EDGE = 72;                // m from the middle out to which trees grow
// Undergrowth: grid step (m), how far from the track or trail it grows, how far it is drawn
// (as models only out to `models`, then as impostors), its share of spots, how patchy it is.
const UNDERGROWTH = [
  { step: 0.27, within: 8, range: 17, keep: 0.9, patch: -0.3, scale: [0.6, 1.5], mix: { GrassA: 3, GrassB: 3, GrassC: 2 } },
  { step: 0.8, within: 12, range: 24, models: 9, keep: 0.6, patch: -0.1, scale: [0.8, 1.9], mix: { FernA: 2, FernB: 3, FernC: 3 } },
  { step: 2.6, within: 16, range: 34, models: 13, keep: 0.4, patch: -0.2, scale: [0.6, 1.1], mix: { ShrubA: 1, ShrubB: 1.4 } },
  { step: 2.7, within: 16, range: 45, keep: 0.22, patch: -1, scale: [0.25, 0.8], mix: { RockA: 1, RockB: 1, RockC: 1 } },
];
const TREES = ['firA', 'firB', 'pineA', 'leafS', 'leafL', 'sapa', 'sapc'];
const TREE_RANGE = 27;          // m out to which trees are drawn as models rather than impostors

const flat = (pts, closed) => new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(x, 0, z)), closed);
export const trail = flat(TRAIL, true);
trail.arcLengthDivisions = 2000;
export const river = flat(RIVER, false);
river.arcLengthDivisions = 2000;

const trailPts = trail.getSpacedPoints(800).flatMap((p) => [p.x, p.z]);
const riverPts = river.getSpacedPoints(1000).flatMap((p) => [p.x, p.z]);
const toRiverLine = nearestTo(riverPts), toTrail = nearestTo(trailPts);
// m from (x, z) to the river's centreline; in the pond, as if to the centreline of a river as wide as the pond.
export function toRiver(x, z) {
  const pond = CHANNEL + (Math.hypot((x - POND.x) / POND.rx, (z - POND.z) / POND.rz) - 1) * POND.rz;
  return Math.max(0, Math.min(toRiverLine(x, z) + 0.18 * noise(x / 0.9, z / 0.9), pond + 0.1 * noise(x / 0.7, z / 0.7)));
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

// A tuft of grass: `blades` curved, tapering blades up to `tall` m, darker towards the root.
function tuft(seed, blades, tall) {
  const rand = mulberry32(seed), pos = [], nor = [], col = [], idx = [];
  for (let b = 0; b < blades; b++) {
    const a = rand() * 2 * Math.PI, r = 0.13 * Math.sqrt(rand()), lean = a + rand() - 0.5, h = tall * (0.5 + 0.5 * rand()), bend = h * (0.25 + 0.6 * rand()), w = 0.0045 + 0.003 * rand();
    const dry = rand() < 0.12 ? 1 : 0, tint = 0.75 + 0.5 * rand(), base = pos.length / 3;
    const rgb = dry ? [0.42, 0.33, 0.14] : [0.13 + 0.07 * rand(), 0.24, 0.045];
    [[0, 1], [0.4, 0.9], [0.75, 0.6], [1, 0]].forEach(([t, wide], i) => {
      const out = r * 1 + bend * t * t, x = Math.cos(a) * r + Math.cos(lean) * (out - r), z = Math.sin(a) * r + Math.sin(lean) * (out - r), y = h * (t - 0.25 * t * t * bend / h);
      for (const side of i < 3 ? [-1, 1] : [0]) {
        pos.push(x - Math.sin(lean) * side * w * wide, y, z + Math.cos(lean) * side * w * wide);
        const n = new THREE.Vector3(Math.cos(lean) * 0.35, 1, Math.sin(lean) * 0.35).normalize();
        nor.push(n.x, n.y, n.z);
        col.push(...rgb.map((c) => c * tint * (0.35 + 0.65 * t)));
      }
    });
    idx.push(base, base + 1, base + 2, base + 2, base + 1, base + 3, base + 2, base + 3, base + 4, base + 4, base + 3, base + 5, base + 4, base + 5, base + 6);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geometry.setIndex(idx);
  return [{ geometry, material: new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6 }), leaf: true, casts: false }];
}

export async function loadNature(loader) {
  const image = (name) => new THREE.TextureLoader().loadAsync(`assets/nature/${name}.webp`);
  const models = [...TREES, 'plants'], maps = ['sky', 'litter', 'litter_n', 'grass', 'trail', 'trail_n', 'pebbles', 'pebbles_n', 'planks', 'planks_n'];
  const [gltfs, textures] = await Promise.all([Promise.all(models.map((n) => loader.loadAsync(`assets/nature/${n}.glb`))), Promise.all(maps.map(image))]);
  const species = {};
  gltfs.forEach((gltf, i) => gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const [name, part] = i < TREES.length ? [TREES[i], o.name] : o.name.split('_');
    if (o.material.map) o.material.map.anisotropy = 8;
    (species[name] ??= []).push({ geometry: o.geometry, material: o.material, leaf: part === 'Leaf', casts: true });
  }));
  Object.assign(species, { GrassA: tuft(1, 20, 0.2), GrassB: tuft(2, 16, 0.3), GrassC: tuft(3, 26, 0.13) });
  return { species, textures: Object.fromEntries(maps.map((n, i) => [n, textures[i]])) };
}

// ---- the ground: one sheet, finest in the middle, coloured by blending scanned leaf litter, grass, trail dirt and pebbles
function groundMesh(lie, map, tex) {
  const n = 250, at = (i) => { const s = (i / n) * 2 - 1; return 45 * s + 105 * s ** 5; }; // ~0.36 m cells near the ride, metres at the rim
  const pos = [], idx = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) pos.push(at(i), lie(at(i), at(j)), at(j));
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + n + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  for (const [name, t] of Object.entries(tex)) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = 4;
    if (!name.endsWith('_n')) t.colorSpace = THREE.SRGBColorSpace;
  }
  const material = new THREE.MeshStandardMaterial({ roughness: 0.95 });
  material.onBeforeCompile = (s) => {
    s.uniforms.lay = { value: map };
    for (const n of ['litter', 'litter_n', 'grass', 'trail', 'trail_n', 'pebbles', 'pebbles_n']) s.uniforms[n] = { value: tex[n] };
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vGround;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvGround = position;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vGround;
      uniform sampler2D lay, litter, litter_n, grass, trail, trail_n, pebbles, pebbles_n;
      const mat2 TURN = mat2( 0.8, 0.6, -0.6, 0.8 );
      vec3 twoScales( sampler2D t, vec2 p, float k ) { return mix( texture2D( t, p ).rgb, texture2D( t, TURN * p * 0.37 + 0.3 ).rgb, k ); }
      vec4 at( sampler2D t, float scale, vec2 p, vec2 dx, vec2 dy ) { return textureGrad( t, p * scale, dx * scale, dy * scale ); } // usable inside an if`)
      .replace('#include <map_fragment>', `
      vec2 p = vGround.xz;
      vec4 here = texture2D( lay, ( p - ${MAP.from.toFixed(1)} ) / ${MAP.size.toFixed(1)} );
      float toRiver = here.r * ${REACH.toFixed(1)}, toTrail = here.g * ${REACH.toFixed(1)};
      float broad = texture2D( litter, p * 0.023 ).g, fine = texture2D( litter, p * 0.31 ).g; // the scans double as noise
      float patchy = smoothstep( 0.35, 0.65, broad + 0.35 * ( fine - 0.4 ) );
      vec3 floorColor = mix( twoScales( litter, p * 0.42, 0.45 ) * vec3( 0.52, 0.47, 0.4 ), twoScales( grass, p * 0.5, 0.4 ) * vec3( 0.29, 0.42, 0.2 ), 0.35 + 0.6 * patchy );
      float onTrail = 1.0 - smoothstep( ${(TRAIL_HALF - 0.2).toFixed(2)}, ${(TRAIL_HALF + 0.3).toFixed(2)}, toTrail + 0.9 * ( fine - 0.42 ) );
      float onStones = 1.0 - smoothstep( ${(CHANNEL + 0.25).toFixed(2)}, ${(CHANNEL + 0.75).toFixed(2)}, toRiver + 0.8 * ( fine - 0.42 ) );
      vec2 dx = dFdx( p ), dy = dFdy( p );
      vec3 bump = texture2D( litter_n, p * 0.42 ).xyz;
      if ( onTrail > 0.0 ) {
        floorColor = mix( floorColor, at( trail, 0.55, p, dx, dy ).rgb * vec3( 1.25, 1.06, 0.86 ), onTrail );
        bump = mix( bump, at( trail_n, 0.55, p, dx, dy ).xyz, onTrail );
      }
      if ( onStones > 0.0 ) {
        floorColor = mix( floorColor, at( pebbles, 0.6, p, dx, dy ).rgb * vec3( 0.95, 0.92, 0.85 ), onStones );
        bump = mix( bump, at( pebbles_n, 0.6, p, dx, dy ).xyz, onStones );
      }
      bump = bump * 2.0 - 1.0;
      float wet = 1.0 - smoothstep( ${(WATER_LEVEL + 0.0).toFixed(2)}, ${(WATER_LEVEL + 0.05).toFixed(2)}, vGround.y );
      diffuseColor.rgb = floorColor * mix( 1.0, 0.5, wet );`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix( roughnessFactor, 0.35, wet );')
      .replace('#include <normal_fragment_maps>', `
      normal = normalize( normal + 0.9 * ( viewMatrix * vec4( bump.x, 0.0, - bump.y, 0.0 ) ).xyz );`)
      .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= here.b; reflectedLight.indirectSpecular *= here.b;\nreflectedLight.directDiffuse *= mix( 1.0, here.b * here.b, smoothstep( 30.0, 37.0, max( abs( p.x ), abs( p.y - 2.0 ) ) ) ); // past the forest shadow map');
  };
  const mesh = new THREE.Mesh(geo, material);
  mesh.receiveShadow = true;
  mesh.renderOrder = 1; // after everything that hides it: it covers half the screen
  return tiled(mesh);
}

// ---- the water: a flat sheet over the channel (the banks hide its edges). Two copies of a ripple pattern drift with the current and
// swap over as each one stretches too far (a flow map); it mirrors the forest at a glancing angle and shows its bed from above.
function ripples() {
  const n = 256, h = new Float32Array(n * n), rand = mulberry32(4);
  for (let w = 0; w < 48; w++) {
    const f = 2 + Math.floor(rand() * 13), a = rand() * 2 * Math.PI, kx = Math.round(f * Math.cos(a)), ky = Math.round(f * Math.sin(a)), ph = rand() * 6.28;
    const wave = Float32Array.from({ length: n }, (_, k) => Math.sin((2 * Math.PI * k) / n + ph) / (1 + Math.hypot(kx, ky)));
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) h[j * n + i] += wave[(kx * i + ky * j) & (n - 1)];
  }
  const data = new Uint8ClampedArray(4 * n * n).fill(255);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const dx = h[j * n + ((i + 1) % n)] - h[j * n + i], dy = h[((j + 1) % n) * n + i] - h[j * n + i];
    data[4 * (j * n + i)] = 128 + 420 * dx; data[4 * (j * n + i) + 1] = 128 + 420 * dy;
  }
  const t = new THREE.DataTexture(new Uint8Array(data.buffer), n, n);
  Object.assign(t, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, anisotropy: 8, needsUpdate: true });
  return t;
}
function waterMesh(lie) {
  const step = 0.35, pos = [], flow = [], depth = [], idx = [], ids = new Map(), N = 1000;
  const corner = (i, j) => {
    const key = `${i},${j}`;
    if (ids.has(key)) return ids.get(key);
    const x = i * step, z = j * step;
    let best = 0, bestD = Infinity;
    for (let k = 0; k <= N; k += 4) { const d = (riverPts[2 * k] - x) ** 2 + (riverPts[2 * k + 1] - z) ** 2; if (d < bestD) { bestD = d; best = k; } }
    const t = river.getTangentAt(best / N), still = 1 / (1 + Math.max(0, Math.sqrt(bestD) - 1) * 2);
    ids.set(key, pos.length / 3);
    pos.push(x, WATER_LEVEL, z); flow.push(t.x * still, t.z * still); depth.push(WATER_LEVEL - lie(x, z));
    return ids.get(key);
  };
  const lo = Math.floor(-60 / step), hi = Math.ceil(60 / step);
  for (let j = lo; j < hi; j++) for (let i = lo; i < hi; i++) {
    if (toRiverLine(i * step, j * step) > 5 || toRiver(i * step, j * step) > CHANNEL + 0.8) continue;
    const a = corner(i, j), b = corner(i, j + 1), c = corner(i + 1, j), d = corner(i + 1, j + 1);
    idx.push(a, b, c, c, b, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(pos.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  geo.setAttribute('flow', new THREE.Float32BufferAttribute(flow, 2));
  geo.setAttribute('depth', new THREE.Float32BufferAttribute(depth, 1));
  geo.setIndex(idx);
  const material = new THREE.MeshStandardMaterial({ color: '#2c3626', roughness: 0.06, transparent: true, depthWrite: false }), drift = { value: 0 };
  material.onBeforeCompile = (s) => {
    s.uniforms.drift = drift;
    s.uniforms.ripples = { value: ripples() };
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec2 flow; attribute float depth; varying vec2 vFlow, vAt; varying float vDepth;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvFlow = flow; vAt = position.xz; vDepth = depth;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float drift; uniform sampler2D ripples; varying vec2 vFlow, vAt; varying float vDepth;')
      .replace('#include <normal_fragment_maps>', `
      float one = fract( drift ), two = fract( drift + 0.5 );
      vec2 r = mix( texture2D( ripples, ( vAt - vFlow * one * ${(FLOW * 4).toFixed(2)} ) * 0.45 ).xy, texture2D( ripples, ( vAt - vFlow * two * ${(FLOW * 4).toFixed(2)} ) * 0.45 + 0.37 ).xy, abs( 2.0 * one - 1.0 ) ) * 2.0 - 1.0;
      r += 0.5 * ( texture2D( ripples, vAt * 0.13 - vFlow * drift * 0.05 ).xy * 2.0 - 1.0 );
      normal = normalize( ( viewMatrix * vec4( 0.10 * r.x, 1.0, 0.10 * r.y, 0.0 ) ).xyz );`)
      .replace('#include <opaque_fragment>', `
      float facing = saturate( dot( normal, geometryViewDir ) ), mirror = 0.02 + 0.98 * pow( 1.0 - facing, 5.0 );
      diffuseColor.a = saturate( mix( 1.0 - exp( - 3.2 * max( vDepth, 0.0 ) / max( facing, 0.25 ) ), 1.0, mirror ) ) * smoothstep( 0.0, 0.03, vDepth );
      #include <opaque_fragment>`);
  };
  const mesh = new THREE.Mesh(geo, material);
  mesh.receiveShadow = true;
  mesh.renderOrder = 2;
  return { mesh, flow: (dt) => { drift.value += dt / 4; } };
}

// ---- plank bridges, wherever the trail crosses the river (the local minima of its distance from the river)
function crossings() {
  const n = 800, d = Array.from({ length: n }, (_, i) => { const p = trail.getPointAt(i / n); return toRiverLine(p.x, p.z); });
  return d.flatMap((v, i) => (v < CHANNEL && v <= d[(i + n - 1) % n] && v < d[(i + 1) % n] ? [i / n] : []));
}
function bridge(u, wood) {
  const p = trail.getPointAt(u), t = trail.getTangentAt(u), span = 2 * CHANNEL + 2.6, planks = Math.round(span / 0.185), rand = mulberry32(5), parts = [];
  const box = (w, h, d, x, y, z, turn = 0) => { // u runs along the grain, each board from its own strip of the texture
    const g = new THREE.BoxGeometry(w, h, d).rotateY(turn).translate(x, y, z), long = Math.max(w, d), from = 0.115 + Math.floor(9 * rand()) / 9; // a board's middle, of the nine in the photo
    const P = g.attributes.position, uv = g.attributes.uv;
    for (let i = 0; i < P.count; i++) uv.setXY(i, from + (P.getZ(i) - z + P.getY(i) - y) * (w === long ? 0.6 : 0), (w === long ? P.getX(i) : P.getZ(i)) * 0.55 + from * 3);
    parts.push(g);
  };
  for (let i = 0; i < planks; i++) box(1.34 + 0.05 * rand(), 0.045, 0.168, 0.03 * (rand() - 0.5), 0.028 + 0.004 * rand(), -span / 2 + 0.09 + i * 0.185, 0.02 * (rand() - 0.5));
  for (const x of [-0.5, 0.5]) box(0.14, 0.16, span, x, -0.075, 0);
  const mesh = new THREE.Mesh(mergeGeometries(parts), wood);
  mesh.position.set(p.x, 0, p.z);
  mesh.rotation.y = Math.atan2(t.x, t.z); // local +Z along the trail
  mesh.castShadow = mesh.receiveShadow = mesh.userData.still = true;
  return mesh;
}

// Builds the woods into `scene`. `rules.near(x, z)` is the distance to the nearest track or scene; `rules.allowed(x, z,
// radius, top, base)` is false where a plant whose crown reaches `radius` sideways between `base` and `top` would touch the track or a
// scene, or hide something the ride shows you (main.js); the trail and the water are kept clear here.
export function buildWoods(renderer, scene, { species: models, textures }, rules) {
  for (const t of [textures.planks, textures.planks_n]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; }
  textures.planks.colorSpace = THREE.SRGBColorSpace;
  const wood = new THREE.MeshStandardMaterial({ map: textures.planks, normalMap: textures.planks_n, color: '#d8d2c8', roughness: 0.85 });
  const coarse = 200, nearAt = new Float32Array((coarse + 1) ** 2); // distance to the ride, on a grid (it is smooth, and asked for often)
  for (let j = 0; j <= coarse; j++) for (let i = 0; i <= coarse; i++) {
    const x = -80 + (i / coarse) * 160, z = -80 + (j / coarse) * 160;
    nearAt[j * (coarse + 1) + i] = rules.near(x, z);
  }
  const near = (x, z) => {
    const u = THREE.MathUtils.clamp((x + 80) / 160 * coarse, 0, coarse - 1e-3), v = THREE.MathUtils.clamp((z + 80) / 160 * coarse, 0, coarse - 1e-3), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, w = coarse + 1;
    return (nearAt[j * w + i] * (1 - a) + nearAt[j * w + i + 1] * a) * (1 - b) + (nearAt[(j + 1) * w + i] * (1 - a) + nearAt[(j + 1) * w + i + 1] * a) * b;
  };
  const lie = (x, z) => height(x, z, toRiver(x, z), Math.min(near(x, z), toTrail(x, z) - TRAIL_HALF));

  // Where everything grows.
  const size = {}, spots = Object.fromEntries(Object.keys(models).map((n) => [n, []])), rand = mulberry32(7);
  for (const [name, parts] of Object.entries(models)) {
    const b = new THREE.Box3(), crown = new THREE.Box3();
    for (const p of parts) { p.geometry.computeBoundingBox(); b.union(p.geometry.boundingBox); if (p.leaf || !TREES.includes(name)) crown.union(p.geometry.boundingBox); }
    size[name] = { top: b.max.y, radius: Math.max(b.max.x, -b.min.x, b.max.z, -b.min.z) * 0.85, base: TREES.includes(name) ? crown.min.y : 0 };
  }
  const pick = (mix) => {
    let r = rand() * Object.values(mix).reduce((a, b) => a + b, 0);
    return Object.keys(mix).find((n) => (r -= mix[n]) < 0) ?? Object.keys(mix)[0];
  };
  const place = (name, x, z, scale, clearWater) => {
    const { radius, top, base } = size[name], reach = base * scale > 3 ? 0.5 : radius * scale; // under a high crown only the trunk is in the way
    if (toTrail(x, z) < TRAIL_HALF + 0.15 + 0.8 * reach || toRiver(x, z) < CHANNEL + clearWater + 0.6 * reach) return;
    if (!rules.allowed(x, z, radius * scale, top * scale, base * scale)) return;
    spots[name].push({ x, y: lie(x, z) - 0.02, z, scale, turn: rand() * 2 * Math.PI });
  };
  for (let x = -EDGE; x < EDGE; x += FOREST[0].step) for (let z = -EDGE + 4; z < EDGE + 8; z += FOREST[0].step) {
    const px = x + rand() * 2.9, pz = z + rand() * 2.9, zone = FOREST.find((f) => near(px, pz) < f.upTo);
    if (rand() < zone.keep) place(pick(zone.mix), px, pz, 0.78 + 0.4 * rand(), 0.4);
  }
  for (const u of UNDERGROWTH) for (let x = -45; x < 45; x += u.step) for (let z = -35; z < 55; z += u.step) {
    const px = x + rand() * u.step, pz = z + rand() * u.step;
    if (rand() > u.keep || Math.min(near(px, pz), toTrail(px, pz)) > u.within || noise(px / 2.3 + 40, pz / 2.3) < u.patch) continue;
    place(pick(u.mix), px, pz, u.scale[0] + (u.scale[1] - u.scale[0]) * rand(), 0.15);
  }

  // The plan-view map: how far the river and the trail are, and how much of the sky the trees leave open.
  const n = MAP.cells, map = new Uint8Array(4 * n * n), sky = new Float32Array(n * n).fill(1), cell = MAP.size / n;
  for (const name of TREES) for (const s of spots[name]) {
    const r = size[name].radius * s.scale * 1.15, ci = (s.x - MAP.from) / cell, cj = (s.z - MAP.from) / cell, k = Math.ceil(r / cell);
    for (let j = Math.max(0, Math.floor(cj - k)); j <= Math.min(n - 1, cj + k); j++) for (let i = Math.max(0, Math.floor(ci - k)); i <= Math.min(n - 1, ci + k); i++) {
      const d = Math.hypot(i + 0.5 - ci, j + 0.5 - cj) * cell;
      if (d < r) sky[j * n + i] *= 1 - 0.3 * (1 - (d / r) ** 2) - 0.35 * Math.max(0, 1 - d / 0.6);
    }
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) map.set([255, 255, 255 * (Math.min(i, j, n - 1 - i, n - 1 - j) < 6 ? 0.35 : Math.max(0.35, sky[j * n + i])), 255], 4 * (j * n + i));
  for (const [pts, channel, dist] of [[riverPts, 0, toRiver], [trailPts, 1, toTrail]]) {
    const done = new Set(), k = Math.ceil(REACH / cell);
    for (let q = 0; q < pts.length; q += 2) {
      const ci = Math.floor((pts[q] - MAP.from) / cell), cj = Math.floor((pts[q + 1] - MAP.from) / cell);
      for (let j = Math.max(0, cj - k); j <= Math.min(n - 1, cj + k); j++) for (let i = Math.max(0, ci - k); i <= Math.min(n - 1, ci + k); i++) {
        const id = j * n + i;
        if (done.has(id)) continue;
        done.add(id);
        map[4 * id + channel] = Math.min(255, (dist(MAP.from + (i + 0.5) * cell, MAP.from + (j + 0.5) * cell) / REACH) * 255);
      }
    }
  }
  const lay = new THREE.DataTexture(map, n, n);
  Object.assign(lay, { magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, needsUpdate: true });

  const { sky: _, ...groundMaps } = textures, water = waterMesh(lie);
  scene.add(groundMesh(lie, lay, groundMaps), water.mesh, ...crossings().map((u) => bridge(u, wood)));
  const reachOf = (name) => { // out to where a species is drawn, and how
    if (TREES.includes(name)) return { range: TREE_RANGE, until: Infinity, photo: [256, 512] };
    const u = UNDERGROWTH.find((u) => u.mix[name]);
    return u.models ? { range: u.models, until: u.range, photo: [128, 128] } : { range: u.range };
  };
  const plants = Object.entries(models).filter(([name]) => spots[name].length)
    .map(([name, parts]) => createSpecies(renderer, scene, parts, spots[name], reachOf(name)));
  const frustum = new THREE.Frustum(), view = new THREE.Matrix4();
  return {
    spots, count: Object.fromEntries(Object.entries(spots).map(([name, s]) => [name, s.length])),
    lie,
    showAll() { for (const p of plants) p.update(); },
    update(dt, camera) {
      tick(dt);
      water.flow(dt);
      frustum.setFromProjectionMatrix(view.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
      for (const p of plants) p.update(camera.position, frustum);
    },
  };
}
