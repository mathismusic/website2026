import { test } from 'node:test';
import assert from 'node:assert/strict';
import { oncePerLap, backToBack } from '../web/replay.js';

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

test('once per lap: waits, plays, holds, resets', () => {
  const played = oncePerLap(10, 30, 6, 40); // start 10, 6 s long, reset at 30 of a 40 s lap
  close(played(31), 0); // after the reset: back on the first frame
  close(played(5), 0); // still waiting
  close(played(10), 0);
  close(played(12.5), 2.5); // playing in real time
  close(played(16), 6);
  close(played(20), 6); // holding the last frame
  close(played(29.9), 6);
});

test('once per lap: a window across the lap boundary', () => {
  const played = oncePerLap(38, 20, 6, 40); // plays 38 -> 4 (next lap)
  close(played(37), 0);
  close(played(39), 1);
  close(played(1), 3); // past the wrap
  close(played(10), 6);
  close(played(21), 0);
});

test('back to back: as many plays as fit, then the first frame', () => {
  const played = backToBack(15, 16.5, 40); // two plays (33 s), then 7 s on the first frame
  close(played(15), 0);
  close(played(20), 5);
  close(played(31.5), 0); // the second play begins (sim reset)
  close(played(35), 3.5);
  close(played(5), 13.5); // 30 s after the start (wrapped): 13.5 s into the second play
  close(played(9), 0); // 34 s after the start: past both plays, holding the first frame
  close(played(14.99), 0);
});
