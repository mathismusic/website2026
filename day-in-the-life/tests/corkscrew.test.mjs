// Run:  node --test tests/*.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { corkscrew } from '../web/corkscrew.js';

const C = { from: [3.2, 0.9, 12.5], length: 14, radius: 0.9 };
const near = (a, b, tol = 1e-9) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) < tol, `${a} vs ${b}`));

test('it leaves as it enters: level, upright, and in line', () => {
  near(corkscrew(C, 0).p, C.from);
  near(corkscrew(C, 1).p, [C.from[0] - C.length, C.from[1], C.from[2]]);
  for (const u of [0, 1]) near(corkscrew(C, u).up, [0, 1, 0]);
  for (const [u, du] of [[0, 1e-4], [1, -1e-4]]) { // the heading there is straight along -x
    const a = corkscrew(C, u).p, b = corkscrew(C, u + du).p;
    assert.ok(Math.hypot(b[1] - a[1], b[2] - a[2]) / Math.abs(b[0] - a[0]) < 1e-3);
  }
});

test('halfway it is upside down, at the top', () => {
  near(corkscrew(C, 0.5).up, [0, -1, 0]);
  near(corkscrew(C, 0.5).p, [C.from[0] - C.length / 2, C.from[1] + 2 * C.radius, C.from[2]]);
});

test('the car always points its up at the axis, `radius` away, so a head there keeps to a straight line', () => {
  for (let i = 0; i <= 100; i++) {
    const { p, up } = corkscrew(C, i / 100);
    near(p.map((x, k) => x + C.radius * up[k]), [p[0], C.from[1] + C.radius, C.from[2]]);
  }
});

test('it rolls once, always the same way', () => {
  let total = 0;
  for (let i = 0; i < 200; i++) {
    const a = corkscrew(C, i / 200).up, b = corkscrew(C, (i + 1) / 200).up;
    const step = Math.atan2(a[1] * b[2] - a[2] * b[1], a[1] * b[1] + a[2] * b[2]);
    assert.ok(step > 0);
    total += step;
  }
  assert.ok(Math.abs(total - 2 * Math.PI) < 1e-9);
});
