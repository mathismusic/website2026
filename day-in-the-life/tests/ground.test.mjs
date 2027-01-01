// Run:  node --test tests/*.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { height, noise, CHANNEL, WATER_LEVEL } from '../web/ground.js';

const FAR = 100; // m: nowhere near the river
const places = Array.from({ length: 400 }, (_, i) => [((i * 37) % 101) - 50.3, ((i * 53) % 97) - 48.7]);

test('it is flat at y = 0 beside the ride, the trail and the scenes', () => {
  for (const [x, z] of places) for (const clear of [0, 0.3, 0.6]) assert.equal(Math.abs(height(x, z, FAR, clear)), 0);
});

test('the river bed lies under the water, the forest floor above it', () => {
  for (const [x, z] of places) {
    for (const river of [0, 0.5, 1.0]) assert.ok(height(x, z, river, 0) < WATER_LEVEL, `bed at ${x}, ${z}`);
    for (const clear of [0, 2, 10, 40]) assert.ok(height(x, z, CHANNEL + 1.2, clear) > WATER_LEVEL, `bank at ${x}, ${z}`);
  }
});

test('no steps: the banks and hills change by centimetres over a centimetre of travel', () => {
  for (const [x, z] of places) {
    for (let d = 0; d < 8; d += 0.01) assert.ok(Math.abs(height(x, z, d + 0.01, 3) - height(x, z, d, 3)) < 0.02, `river ${d}`);
    for (let d = 0; d < 40; d += 0.05) assert.ok(Math.abs(height(x, z, FAR, d + 0.05) - height(x, z, FAR, d)) < 0.02, `clear ${d}`);
  }
});

test('the noise is smooth, repeatable, and stays in [-1, 1]', () => {
  for (const [x, z] of places) {
    const n = noise(x, z);
    assert.ok(Math.abs(n) <= 1 && n === noise(x, z) && Math.abs(noise(x + 1e-4, z) - n) < 1e-3);
  }
});
