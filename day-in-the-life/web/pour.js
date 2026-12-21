// Water for the pour cell (blender/scene_pour.py, tools/export_pour_demo.py). The sim's water is an analytic
// model, not particles (robot_source/pour/README.md section 6), drawn the way the sim's own pages draw it:
//  - in each vessel, a cylinder of the bore (the vessel node's local +y, from z0 to z1) cut by a world-horizontal
//    plane at the free surface, `level` metres above the vessel's origin, keeping what is below;
//  - the jet, a tube along p(t) = p0 + v0 t - g t^2 / 2 (Y-up) for t in [0, jet_t].
// main.js must set renderer.localClippingEnabled = true and call update() after posing the bodies each frame.
// three.js is only used inside createWater, so node can test the pure helpers with 'three' stubbed (tests/pour.test.mjs).
import * as THREE from 'three';

const MIN_ML = 0.05; // a vessel's water is hidden below this (README)

// The water fields at frame x (fractional), interpolated like the poses. The jet is interpolated only while it
// runs at both ends; across its start or end it takes the nearer frame (its fields are 0 where it is off).
export function waterAt(demo, x) {
  const i = Math.min(Math.max(Math.floor(x), 0), demo.frames - 1), j = Math.min(i + 1, demo.frames - 1);
  const a = Math.min(Math.max(x - i, 0), 1);
  const lerp = (A, B, s) => (typeof A === 'number' ? A + (B - A) * s : A.map((v, k) => v + (B[k] - v) * s));
  const both = demo.jet_t[i] > 0 && demo.jet_t[j] > 0, near = a < 0.5 ? i : j;
  const at = (f) => lerp(demo[f][i], demo[f][j], a), jet = (f) => (both ? at(f) : demo[f][near]);
  return { ml: at('water_ml'), level: at('level'), t: jet('jet_t'), p0: jet('jet_p0'), v0: jet('jet_v0'), r: jet('jet_r') };
}

// The jet's point t seconds after it leaves the beaker (Y-up, gravity along -y).
export function jetPoint(p0, v0, g, t) {
  return [p0[0] + v0[0] * t, p0[1] + v0[1] * t - 0.5 * g * t * t, p0[2] + v0[2] * t];
}

// Adds the water to `cell` (the loaded pour.glb scene, whose body nodes main.js poses from `demo`, the parsed
// pour_demo.json) and returns update(x): call it with the same frame x (seconds * demo.fps) the bodies were posed at.
export function createWater(cell, demo) {
  const material = () => {
    const m = new THREE.MeshStandardMaterial({ color: 0x3d8fd6, roughness: 0.15, transparent: true, opacity: 0.75, side: THREE.DoubleSide });
    m.userData.outlineParameters = { visible: false }; // no ink lines from main.js's OutlineEffect
    return m;
  };
  const vessels = demo.vessels.map(({ body, r, z0, z1 }) => {
    const node = cell.getObjectByName(body), plane = new THREE.Plane(), mat = material();
    mat.clippingPlanes = [plane]; // world coordinates
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r, z1 - z0, 40).translate(0, (z0 + z1) / 2, 0), mat);
    node.add(mesh); // rides with the vessel
    return { node, mesh, plane };
  });
  const jet = new THREE.Mesh(new THREE.BufferGeometry(), material());
  cell.add(jet); // its points are in the cell's frame
  const down = new THREE.Vector3(0, -1, 0), surface = new THREE.Vector3();

  return function update(x) {
    const w = waterAt(demo, x);
    vessels.forEach((v, k) => {
      v.mesh.visible = w.ml[k] >= MIN_ML;
      // The free surface: straight above the vessel's origin in the cell's frame, then into world coordinates
      // through the cell's whole parent chain (getWorldPosition refreshes the world matrices first).
      cell.worldToLocal(v.node.getWorldPosition(surface)); // the vessel's origin, cell frame (Y-up)
      surface.y += w.level[k];
      v.plane.setFromNormalAndCoplanarPoint(down, surface).applyMatrix4(cell.matrixWorld);
    });
    jet.visible = w.t > 0;
    if (jet.visible) {
      const curve = new THREE.Curve();
      curve.getPoint = (u, out = new THREE.Vector3()) => out.fromArray(jetPoint(w.p0, w.v0, demo.g, u * w.t));
      jet.geometry.dispose();
      jet.geometry = new THREE.TubeGeometry(curve, 24, w.r, 8);
    }
  };
}
