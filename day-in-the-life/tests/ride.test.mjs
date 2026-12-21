// Run:  node --test tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { simulateRide } from '../web/ride.js';

const G = 9.81;
const frictionless = { mu: 0, cdA: 0 };

// A closed track over a horizontal circle of radius R with height h(theta), sampled by angle
// (close enough to arc length for these tests); tangents and curvature by central differences.
function loopTrack(N, R, h) {
  const pts = Array.from({ length: N + 1 }, (_, i) => {
    const a = (2 * Math.PI * i) / N;
    return { x: R * Math.cos(a), y: h(a), z: R * Math.sin(a) };
  });
  const len = (a) => Math.hypot(a.x, a.y, a.z);
  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const scale = (a, s) => ({ x: a.x * s, y: a.y * s, z: a.z * s });
  const ds = pts.slice(0, N).reduce((acc, p, i) => acc + len(sub(pts[i + 1], p)), 0) / N;
  const at = (i) => pts[(i + N) % N];
  const tangent = pts.map((_, i) => { const d = sub(at(i + 1), at(i - 1)); return scale(d, 1 / len(d)); });
  const curvature = tangent.map((_, i) => scale(sub(tangent[(i + 1) % N], tangent[(i - 1 + N) % N]), 1 / (2 * ds)));
  return { ds, y: pts.map((p) => p.y), tangent, curvature };
}

// A straight, level track (for G and drive tests): tangent +x, no curvature.
function flat(N, ds) {
  return {
    ds, y: new Array(N + 1).fill(0),
    tangent: Array.from({ length: N + 1 }, () => ({ x: 1, y: 0, z: 0 })),
    curvature: Array.from({ length: N + 1 }, () => ({ x: 0, y: 0, z: 0 })),
  };
}

test('frictionless, no drives: v^2 = v0^2 + 2 g (h0 - h) everywhere', () => {
  const track = loopTrack(2000, 20, (a) => 2 + 1.5 * Math.sin(3 * a));
  const v0 = 6;
  const r = simulateRide({ ...track, zones: [], params: { ...frictionless, start: 0, v0 } });
  for (let i = 0; i <= 2000; i++) {
    const expected = v0 ** 2 + 2 * G * (track.y[0] - track.y[i]);
    assert.ok(Math.abs(r.v[i] ** 2 - expected) / expected < 1e-9, `sample ${i}`);
  }
  assert.equal(r.stall, null);
});

test('energy ledger closes with friction, drag, lift, brake and booster', () => {
  const N = 3000;
  const track = loopTrack(N, 25, (a) => 3 + 2.5 * Math.sin(a)); // one hill, crest at sample 750
  const zones = [
    { kind: 'lift', from: 2250, to: 750, speed: 2.5 },            // bottom to crest, wrapping past sample 0
    { kind: 'brake', from: 1000, to: 1200, speed: 3, maxAccel: 4 },
    { kind: 'booster', from: 1600, to: 1900, speed: 4, maxAccel: 1.5 },
  ];
  const r = simulateRide({ ...track, zones });
  assert.equal(r.stall, null);
  assert.ok(r.energy.ledgerError < 1e-12, `ledger error ${r.energy.ledgerError}`);
  assert.ok(r.energy.lossPerLap > 0);
  const sum = r.energy.driveByKind.lift + r.energy.driveByKind.brake + r.energy.driveByKind.booster;
  assert.ok(Math.abs(sum - r.energy.drivePerLap) < 1e-9 * Math.abs(r.energy.drivePerLap));
  assert.ok(r.energy.driveByKind.brake <= 0 && r.energy.driveByKind.lift >= 0);
});

test('a brake never speeds the car up; a booster reaches its target at the allowed rate', () => {
  const N = 2000, ds = 0.05;
  const braked = simulateRide({ ...flat(N, ds), zones: [{ kind: 'brake', from: 100, to: 1900, speed: 2, maxAccel: 3 }],
    params: { ...frictionless, start: 0, v0: 10 } }); // frictionless, so after braking the speed holds at the target
  for (let i = 0; i < 1900; i++) assert.ok(braked.v[i + 1] <= braked.v[i] + 1e-12, `sample ${i}`);
  assert.ok(Math.abs(braked.v[1500] - 2) < 1e-9); // reached and held the target

  const a = 1.5, v0 = 1, vt = 4;
  const boosted = simulateRide({ ...flat(N, ds), zones: [{ kind: 'booster', from: 0, to: 1999, speed: vt, maxAccel: a }],
    params: { ...frictionless, start: 0, v0 } });
  for (let i = 0; i < N - 1; i++) assert.ok(Math.abs(boosted.v[i + 1] ** 2 - boosted.v[i] ** 2) / 2 <= a * ds + 1e-12);
  const reach = Math.ceil((vt ** 2 - v0 ** 2) / (2 * a) / ds); // samples needed at full acceleration
  assert.ok(boosted.v[reach - 1] < vt && Math.abs(boosted.v[reach] - vt) < 1e-9);
});

test('a hill taller than the available energy is reported as a stall, not NaN', () => {
  const N = 2000, ds = 0.05, v0 = 3, hill = 1.0; // v0^2 / 2g = 0.459 m of climb available
  const track = flat(N, ds);
  track.y = track.y.map((_, i) => hill * Math.exp(-((((i - 1000) * ds) / 5) ** 2)));
  track.tangent = track.y.map((_, i) => {
    const s = (track.y[Math.min(i + 1, N)] - track.y[Math.max(i - 1, 0)]) / (2 * ds);
    return { x: Math.sqrt(1 - s * s), y: s, z: 0 };
  });
  const r = simulateRide({ ...track, zones: [], params: { ...frictionless, start: 0, v0 } });
  assert.ok(r.v.every(Number.isFinite) && r.minSpeed > 0);
  assert.ok(r.stall !== null);
  assert.ok(Math.abs(r.stall.shortfall - (hill - v0 ** 2 / (2 * G))) < 0.01, `shortfall ${r.stall.shortfall}`);
});

test('felt G: 1 g level and straight; 1 + v^2/(gR) at the bottom of a dip', () => {
  const N = 400, ds = 0.1, R = 6;
  const track = flat(N, ds);
  track.curvature[200] = { x: 0, y: 1 / R, z: 0 }; // bottom of a dip: centre straight above
  const r = simulateRide({ ...track, zones: [], params: { ...frictionless, start: 0, v0: 8 } });
  assert.ok(Math.abs(r.gVertical[50] - 1) < 1e-12 && Math.abs(r.gLateral[50]) < 1e-12);
  assert.ok(Math.abs(r.gVertical[200] - (1 + r.v[200] ** 2 / (G * R))) < 1e-12);

  const turning = flat(N, ds);
  turning.curvature[200] = { x: 0, y: 0, z: 1 / R }; // level turn: centre to the side
  const t = simulateRide({ ...turning, zones: [], params: { ...frictionless, start: 0, v0: 8 } });
  const lateral = t.v[200] ** 2 / (G * R);
  assert.ok(Math.abs(Math.abs(t.gLateralFlat[200]) - lateral) < 1e-12);
  const banked = simulateRide({ ...turning, zones: [], bank: t.bankZeroLateral, params: { ...frictionless, start: 0, v0: 8 } });
  assert.ok(Math.abs(banked.gLateral[200]) < 1e-12 && Math.abs(banked.gVertical[200] - Math.hypot(1, lateral)) < 1e-12);
});

test('lap time is the trapezoid integral of ds / v, and t[N] equals it', () => {
  const track = loopTrack(1500, 15, (a) => 2 + Math.sin(2 * a));
  const r = simulateRide({ ...track, zones: [], params: { ...frictionless, start: 0, v0: 5 } });
  let lap = 0;
  for (let i = 0; i < 1500; i++) lap += track.ds * (1 / r.v[i] + 1 / r.v[i + 1]) / 2;
  assert.ok(Math.abs(lap - r.lap) < 1e-12 * lap && r.t[1500] === r.lap && r.t[0] === 0);
});

test('a dwell holds the car at the end of its zone: the lap gains exactly that time, speeds are unchanged', () => {
  const N = 2000;
  const track = loopTrack(N, 20, (a) => 3 + 2 * Math.sin(a)); // one hill, crest at sample 500
  const lift = { kind: 'lift', from: 1500, to: 500, speed: 2 };
  const plain = simulateRide({ ...track, zones: [lift] });
  const held = simulateRide({ ...track, zones: [{ ...lift, dwell: 3 }] });
  assert.ok(Math.abs(held.lap - plain.lap - 3) < 1e-9);
  assert.deepEqual(held.v, plain.v);
  for (let i = 0; i <= N; i++) {
    const shift = i > 500 ? 3 : 0; // the car waits between samples 500 and 501
    assert.ok(Math.abs(held.t[i] - plain.t[i] - shift) < 1e-9, `sample ${i}`);
  }
});
