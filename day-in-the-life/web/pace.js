// How often and how finely to draw. A machine that can't hold 60 frames a second gets fewer pixels, and if that isn't enough
// a steady 30 at full sharpness: an even 30 looks smoother than an uneven 45.
const SLACK = 1.08, SOFTEST = 0.85; // a frame may take this much longer than planned; below this sharpness, drop to 30 instead

export function createPace() {
  let due = 0, average = 1 / 60;
  const pace = {
    rate: 60,      // frames per second
    sharpness: 1,  // share of the full resolution, along each side

    // Is it time for the next frame, at `rate` or at most `limit`? Counts from when the last one was due, not when it came, so
    // that a screen whose refresh isn't a multiple of the rate still averages it.
    isDue(time, limit = Infinity) {
      if (time < due - 1) return false; // 1 ms: browsers round the time
      due = Math.max(due + 1000 / Math.min(pace.rate, limit), time);
      return true;
    },

    // Takes note that a frame came dt seconds after the last one. True if that changed the pace.
    drew(dt) {
      average += (Math.min(dt, 2 / pace.rate) - average) / pace.rate; // over about a second, so that one hitch doesn't count
      if (average < SLACK / pace.rate) return false;
      if (pace.sharpness > SOFTEST) pace.sharpness *= 0.9;
      else if (pace.rate === 60) Object.assign(pace, { rate: 30, sharpness: 1 });
      else return false;
      average = 1 / pace.rate;
      return true;
    },
  };
  return pace;
}
