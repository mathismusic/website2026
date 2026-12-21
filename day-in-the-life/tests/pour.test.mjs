// web/pour.js's pure helpers: the water fields between frames, and the jet's curve on the real replay.
// pour.js imports 'three' (a CDN import map in the page) but only uses it inside createWater, so it is stubbed here.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';

registerHooks({
  resolve: (specifier, context, next) =>
    specifier === 'three' ? { url: 'data:text/javascript,export {}', shortCircuit: true } : next(specifier, context),
});
const { waterAt, jetPoint } = await import('../web/pour.js');

const close = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);

test('jet point: released at p0, then falls along -y (Y-up) under g', () => {
  const p0 = [0.3, 0.56, -0.4], v0 = [-0.1, 0.2, 0.05], g = 9.81;
  assert.deepEqual(jetPoint(p0, v0, g, 0), p0);
  const [x, y, z] = jetPoint(p0, v0, g, 0.08);
  close(x, 0.3 - 0.1 * 0.08);
  close(y, 0.56 + 0.2 * 0.08 - 0.5 * g * 0.08 * 0.08);
  close(z, -0.4 + 0.05 * 0.08);
});

test('water fields: lerped like the poses; the jet only between frames where it runs', () => {
  const demo = { // jet off, on, on
    frames: 3, water_ml: [[100, 0], [90, 10], [80, 20]], level: [[0.02, -0.01], [0.01, 0.0], [0.0, 0.01]],
    jet_t: [0, 0.06, 0.08], jet_p0: [[0, 0, 0], [1, 1, 1], [2, 2, 2]], jet_v0: [[0, 0, 0], [0, 0, 1], [0, 0, 3]], jet_r: [0, 0.002, 0.004],
  };
  const w = waterAt(demo, 1.5);
  assert.deepEqual(w.ml, [85, 15]);
  close(w.level[0], 0.005); close(w.t, 0.07); close(w.r, 0.003);
  assert.deepEqual(w.p0, [1.5, 1.5, 1.5]); assert.deepEqual(w.v0, [0, 0, 2]);
  assert.equal(waterAt(demo, 0.4).t, 0); // across the jet's start: the nearer frame, not a jet from (0, 0, 0)
  assert.deepEqual(waterAt(demo, 0.6).p0, [1, 1, 1]);
  assert.deepEqual(waterAt(demo, 0.6).ml, [94, 6]); // the volumes still lerp
  assert.deepEqual(waterAt(demo, 7).ml, [80, 20]); // past the end: holds the last frame
});

// xyzw quaternion q applied to v
const rotate = ([x, y, z, w], v) => {
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
};

test('replay: every jet frame ends on the tube mouth, inside the bore', () => {
  const demo = JSON.parse(readFileSync(new URL('../web/assets/pour_demo.json', import.meta.url)));
  const b = demo.bodies.indexOf('tube'), tube = demo.vessels.find((v) => v.body === 'tube');
  let frames = 0;
  for (let k = 0; k < demo.frames; k++) {
    if (!(demo.jet_t[k] > 0)) continue;
    frames++;
    const w = waterAt(demo, k), pose = demo.poses[k].slice(7 * b, 7 * b + 7);
    const end = jetPoint(w.p0, w.v0, demo.g, w.t).map((c, i) => c - pose[i]);
    const [qx, qy, qz, qw] = pose.slice(3);
    const local = rotate([-qx, -qy, -qz, qw], end); // in the tube's frame: its axis is +y
    close(local[1], tube.z1, 1e-4); // the mouth plane
    assert.ok(Math.hypot(local[0], local[2]) + w.r < tube.r, `frame ${k}: ${local}`);
  }
  assert.equal(frames, 47);
});
