// When a recorded simulation plays on the lap clock: each returns played(t) = seconds into the recording at
// lap time t (period `lap`). Pure functions, so tests/replay.test.mjs can check them without a page.

const mod = (x, m) => ((x % m) + m) % m;

// Once per lap: waits on its first frame until `start`, plays, holds its last frame, and is back on its first
// frame from `reset` (which must fall outside the playing window [start, start + length]).
export function oncePerLap(start, reset, length, lap) {
  return (t) => Math.min(Math.max(mod(t - reset, lap) - mod(start - reset, lap), 0), length);
}

// Back to back from `start`, as many plays as fit in a lap; the first frame fills the rest of the lap.
export function backToBack(start, length, lap) {
  const plays = Math.floor(lap / length);
  return (t) => {
    const c = mod(t - start, lap);
    return c < plays * length ? c % length : 0;
  };
}
