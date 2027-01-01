// web/sightlines.js: when a plant hides a sightline, and plan distances to a point set.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { blocksSight, nearestTo } from '../web/sightlines.js';

const line = [[0, 1.5, 0, 10, 1.5, 0]]; // eye at 1.5 m looking 10 m along +x, level

test('a tall tree on the line blocks it; one beside it (beyond its reach) does not', () => {
  assert.equal(blocksSight(line, 5, 0.5, 1.0, 6), true);
  assert.equal(blocksSight(line, 5, 1.2, 1.0, 6), false);
});

test('a plant lower than the line does not block it, however close', () => {
  assert.equal(blocksSight(line, 5, 0, 1.0, 1.4), false); // a fern under a 1.5 m sightline
  assert.equal(blocksSight(line, 5, 0, 1.0, 1.6), true);
});

test('the height is taken where the line passes the plant: looking down from the lift clears a low tree near the target', () => {
  const down = [[0, 7, 0, 10, 1, 0]]; // from 7 m up down to a scene at 1 m
  assert.equal(blocksSight(down, 2, 0, 1.0, 5), false); // the line is at 5.8 m over x = 2
  assert.equal(blocksSight(down, 8, 0, 1.0, 5), true);  // ... and at 2.2 m over x = 8
});

test('beyond either end the distance is to the endpoint', () => {
  assert.equal(blocksSight(line, -1.5, 0, 1.0, 6), false); // 1.5 m behind the eye
  assert.equal(blocksSight(line, 10.8, 0, 1.0, 6), true);  // 0.8 m past the target, within reach
});

test('nearestTo finds the nearest point', () => {
  assert.equal(nearestTo([0, 0, 3, 4])(3, 0), 3);
  assert.equal(nearestTo([0, 0, 3, 4])(6, 8), 5);
  assert.equal(nearestTo([])(1, 1), Infinity);
});

test('nearestTo skips no point that matters: it equals a plain search, on a curve with an uneven step and a break in it', () => {
  const points = [];
  for (let i = 0; i < 400; i++) { const a = (i / 400) ** 1.5 * 9; points.push(4 * a * Math.cos(a) + (i > 250 ? 15 : 0), 3 * a * Math.sin(a)); }
  const nearest = nearestTo(points);
  for (let x = -80; x <= 80; x += 3.7) for (let z = -80; z <= 80; z += 4.1) {
    let best = Infinity;
    for (let i = 0; i < points.length; i += 2) best = Math.min(best, Math.sqrt((points[i] - x) ** 2 + (points[i + 1] - z) ** 2));
    assert.equal(nearest(x, z), best);
  }
});
