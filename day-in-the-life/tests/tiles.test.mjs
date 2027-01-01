// Run:  node --test tests/*.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tileCorners } from '../web/tiles.js';

const N = 20; // a flat grid of N x N squares, 1 m each, centred on the origin
const points = Array.from({ length: (N + 1) ** 2 }, (_, k) => [(k % (N + 1)) - N / 2, Math.floor(k / (N + 1)) - N / 2]);
const index = [];
for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const a = j * (N + 1) + i, b = a + N + 1; index.push(a, b, a + 1, a + 1, b, b + 1); }
const position = (list) => ({ count: list.length, getX: (i) => list[i][0], getZ: (i) => list[i][1] });
const indexed = { attributes: { position: position(points) }, index: { count: index.length, getX: (i) => index[i] } };
const loose = { attributes: { position: position(index.map((i) => points[i])) }, index: null };
const triangles = (corners) => Array.from({ length: corners.length / 3 }, (_, k) => corners.slice(3 * k, 3 * k + 3).join());

test('every triangle lands in exactly one tile, with its winding kept', () => {
  assert.deepEqual(tileCorners(indexed, 5).flatMap(triangles).sort(), triangles(index).sort());
});

test('a mesh without an index is split the same way', () => {
  assert.deepEqual(tileCorners(loose, 5).map((t) => t.length), tileCorners(indexed, 5).map((t) => t.length));
  assert.deepEqual(tileCorners(loose, 5).flat().sort((a, b) => a - b), index.map((_, i) => i));
});

test('a tile spans no more than its size and one triangle', () => {
  const tiles = tileCorners(indexed, 5);
  assert.equal(tiles.length, 16);
  for (const t of tiles) for (const axis of [0, 1]) {
    const along = t.map((i) => points[i][axis]);
    assert.ok(Math.max(...along) - Math.min(...along) <= 5 + 1);
  }
});
