// How web/pace.js picks the frame rate and resolution.  Run: node --test tests/pace.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { createPace } from '../web/pace.js';

// Runs a screen of `hz` for `seconds` on a machine that needs cost(sharpness) seconds a frame; returns the frames drawn in the last 2 s.
function play(pace, hz, seconds, cost = () => 0, limit) {
  const drawn = [];
  let free = 0;
  for (let k = 0; k < seconds * hz; k++) {
    const time = k / hz;
    if (time < free - 1e-9 || !pace.isDue(time * 1000, limit)) continue;
    if (drawn.length && !limit) pace.drew(time - drawn.at(-1));
    drawn.push(time);
    free = time + cost(pace.sharpness);
  }
  return drawn.filter((t) => t >= seconds - 2).length;
}

test('every common screen gets 60 frames a second at full sharpness from a fast machine', () => {
  for (const hz of [60, 75, 90, 120, 144, 165]) {
    const pace = createPace(), frames = play(pace, hz, 20);
    assert.ok(Math.abs(frames - 120) <= 2, `${hz} Hz: ${frames / 2} a second`);
    assert.deepEqual([pace.rate, pace.sharpness], [60, 1], `${hz} Hz`);
  }
});

test('a machine that only needs fewer pixels keeps 60', () => {
  const pace = createPace(), frames = play(pace, 60, 30, (s) => 0.0185 * s * s);
  assert.equal(pace.rate, 60);
  assert.ok(pace.sharpness < 1 && Math.abs(frames - 120) <= 2, `${frames / 2} a second`);
});

test('a slower one settles at an even 30, sharp again', () => {
  const pace = createPace(), frames = play(pace, 60, 40, (s) => 0.028 * s * s);
  assert.deepEqual([pace.rate, pace.sharpness], [30, 1]);
  assert.ok(Math.abs(frames - 60) <= 1, `${frames / 2} a second`);
});

test('the slowest gives up pixels at 30 too, then stays put', () => {
  const pace = createPace();
  play(pace, 60, 60, () => 0.1);
  assert.equal(pace.rate, 30);
  assert.ok(Math.abs(pace.sharpness - 0.81) < 1e-9);
  assert.equal(pace.drew(1), false);
});

test('one hitch changes nothing', () => {
  const pace = createPace();
  for (let k = 0; k < 120; k++) assert.equal(pace.drew(k === 60 ? 2 : 1 / 60), false);
});

test('a paused ride draws at most 30', () => {
  assert.ok(Math.abs(play(createPace(), 60, 10, undefined, 30) - 60) <= 1);
});
