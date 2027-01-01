// The coaster's steelwork, as on modern triangular-truss track: two running rails over one spine tube, joined by
// struts (a cross-tie between the rails at every node, and a zigzag down each side to the spine), its supports, and
// the lift's chain.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { tiled } from './scatter.js';

const RAIL_DEPTH = 0.04;   // m from the wheels' running height down to the rail tubes' centres (= their radius)
const SPINE_DEPTH = 0.55;  // m down to the spine's
const NODE = 0.7;          // m between nodes
const LINK = 0.16;         // m of chain per texture repeat (one inner and one outer link)
const TOOTH = 0.15;        // m between the anti-rollback rack's teeth
const SECTION = 14;        // nodes per track section; sections bolt together at flanges
const RED = '#a82f25', GALVANISED = '#9a9fa3', STEEL = '#55585c', WORN = '#b9bcbf';

const down = (f, depth, side = 0) => f.position.clone().addScaledVector(f.right, side).addScaledVector(f.up, -depth);
const basis = (f) => new THREE.Matrix4().makeBasis(f.right, f.up, f.forward.clone().negate());

function bar(a, b, radius, sides = 8) { // a round strut from a to b
  const d = b.clone().sub(a), length = d.length();
  return new THREE.CylinderGeometry(radius, radius, length, sides)
    .applyQuaternion(new THREE.Quaternion().setFromUnitVectors(THREE.Object3D.DEFAULT_UP, d.divideScalar(length)))
    .translate(...a.clone().lerp(b, 0.5).toArray());
}

function chainTexture() { // side plates and pins, clear between them
  const c = document.createElement('canvas');
  c.width = 64; c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = '#6d7176';
  g.fillRect(12, 0, 9, 64); g.fillRect(43, 0, 9, 64);    // the inner link's plates
  g.fillRect(2, 56, 9, 80); g.fillRect(53, 56, 9, 80);   // the outer link's
  g.fillRect(2, 0, 9, 8); g.fillRect(53, 0, 9, 8);
  g.fillStyle = '#94989c';
  g.fillRect(2, 1, 60, 6); g.fillRect(2, 57, 60, 6);   // pins
  const map = new THREE.CanvasTexture(c);
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

// frameAt(u): the cart frame at arc-length fraction u; lift: [from, to] as such fractions; rolls(u): is u on the corkscrew?
export function buildTrack(scene, { frameAt, gauge, length, lift, rolls }) {
  const paint = (color, roughness = 0.45, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness });
  const add = (parts, material) => {
    const mesh = new THREE.Mesh(mergeGeometries(parts), material);
    mesh.castShadow = mesh.receiveShadow = mesh.userData.still = true;
    scene.add(tiled(mesh));
  };
  const tube = (depth, side, radius) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(
    Array.from({ length: 1200 }, (_, i) => down(frameAt(i / 1200), depth, side)), true), 1200, radius, radius > 0.05 ? 12 : 10, true);

  const red = [tube(RAIL_DEPTH, -gauge, 0.04), tube(RAIL_DEPTH, gauge, 0.04), tube(SPINE_DEPTH, 0, 0.07)];
  const posts = [], concrete = [];
  const nodes = Math.round(length / NODE);
  const post = (p) => { // from the spine down to a concrete footing
    posts.push(bar(p.clone().setY(0), p, 0.065, 14), new THREE.CylinderGeometry(0.13, 0.13, 0.02, 14).translate(p.x, 0.17, p.z));
    const footing = new THREE.CylinderGeometry(0.21, 0.24, 0.24, 20), uv = footing.attributes.uv; // sunk 8 cm into the ground
    for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * 0.9 + p.x, uv.getY(i) * 0.25 + p.z);
    concrete.push(footing.translate(p.x, 0.04, p.z));
  };
  for (let i = 0; i < nodes; i++) {
    const f = frameAt(i / nodes), [left, right] = [-gauge, gauge].map((side) => down(f, RAIL_DEPTH, side));
    red.push(bar(left, right, 0.022));
    if (i % SECTION === 0) {
      const along = f.forward.clone().multiplyScalar(0.02);
      for (const [p, radius] of [[left, 0.062], [right, 0.062], [down(f, SPINE_DEPTH), 0.115]]) red.push(bar(p.clone().sub(along), p.clone().add(along), radius, 14));
    }
    for (const near of [i - 0.5, i + 0.5]) {
      const spine = down(frameAt(((near + nodes) % nodes) / nodes), SPINE_DEPTH);
      red.push(bar(left, spine, 0.022), bar(right, spine, 0.022));
    }
    if (rolls(i / nodes)) { // posts only where the track lies on its side, so the spine is outside the car's path
      const next = frameAt((i + 1) / nodes);
      if (f.up.y * next.up.y <= 0) post(down(f, SPINE_DEPTH));
    } else if (i % 5 === 0) post(down(f, SPINE_DEPTH)); // elsewhere every ~3.5 m
  }
  add(red, paint(RED, 0.38));
  add(posts, paint(GALVANISED, 0.5, 0.65));
  const photo = (name) => {
    const t = new THREE.TextureLoader().load(`assets/nature/${name}.webp`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    return t;
  };
  const map = photo('concrete');
  map.colorSpace = THREE.SRGBColorSpace;
  add(concrete, new THREE.MeshStandardMaterial({ map, normalMap: photo('concrete_n'), color: '#c9c7c1', roughness: 0.95 }));

  // The rails' running surface, which the wheels keep bare and bright.
  const worn = { at: [], index: [] };
  for (const side of [-gauge, gauge]) {
    const first = worn.at.length / 3, n = 1600;
    for (let i = 0; i <= n; i++) {
      const f = frameAt((i % n) / n);
      for (const edge of [-0.011, 0.011]) worn.at.push(...down(f, -0.001, side + edge).toArray());
      if (i < n) { const k = first + 2 * i; worn.index.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
    }
  }
  const strip = new THREE.BufferGeometry();
  strip.setAttribute('position', new THREE.Float32BufferAttribute(worn.at, 3));
  strip.setIndex(worn.index);
  strip.computeVertexNormals();
  const bright = paint(WORN, 0.32, 0.9);
  bright.side = THREE.DoubleSide;
  scene.add(new THREE.Mesh(strip, bright));

  // The lift: the chain, a ribbon between the rails whose texture runs uphill, and the rack beside it that a car's
  // anti-rollback dogs would drop into.
  const liftLength = ((lift[1] - lift[0] + 1) % 1) * length;
  const onLift = (s) => frameAt((lift[0] + s / length) % 1);
  const at = [], uv = [], index = [], steps = Math.round(liftLength / 0.1);
  for (let i = 0; i <= steps; i++) {
    const s = (i / steps) * liftLength, f = onLift(s);
    for (const side of [-1, 1]) { at.push(...down(f, 0.008, side * 0.05).toArray()); uv.push((side + 1) / 2, s / LINK); }
    if (i < steps) index.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(at, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(index);
  geo.computeVertexNormals();
  const material = paint('#ffffff', 0.4, 0.8), links = material.map = chainTexture();
  material.alphaTest = 0.5;
  material.side = THREE.DoubleSide;
  scene.add(new THREE.Mesh(geo, material));

  const tooth = new THREE.ExtrudeGeometry(new THREE.Shape([[0, 0], [TOOTH, 0], [TOOTH, 0.04]].map((p) => new THREE.Vector2(...p))),
    { depth: 0.03, bevelEnabled: false }).rotateY(Math.PI / 2); // each rises uphill, then drops: a car can't roll back over it
  const rack = [];
  for (let s = 0; s < liftLength; s += TOOTH) {
    const f = onLift(s);
    rack.push(tooth.clone().applyMatrix4(basis(f).setPosition(down(f, 0.03, 0.11))));
  }
  add(rack, paint(STEEL, 0.45, 0.6));

  return { chain: (travel) => { links.offset.y = -(travel / LINK) % 1; } };
}
