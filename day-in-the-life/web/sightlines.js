// What the forest must not hide. A sightline is a segment from the rider's eye to something the ride shows them,
// [ax, ay, az, bx, by, bz] (Y-up, metres). A plant standing at plan position (x, z), reaching `radius` sideways and
// `top` high, blocks it if the segment passes within `radius` of its trunk in plan view while below its top and above
// the `base` of its crown there. Pure (no three.js), so tests/sightlines.test.mjs can check it directly.
export function blocksSight(lines, x, z, radius, top, base = 0) {
  for (const [ax, ay, az, bx, by, bz] of lines) {
    const dx = bx - ax, dz = bz - az, len2 = dx * dx + dz * dz;
    const s = len2 > 0 ? Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / len2)) : 0; // closest point in plan
    const px = ax + s * dx - x, pz = az + s * dz - z;
    if (px * px + pz * pz < radius * radius && ay + s * (by - ay) < top && ay + s * (by - ay) > base) return true;
  }
  return false;
}

// A function of (x, z): the plan distance to the nearest of `points` (a flat [x0, z0, x1, z1, ...] array along a curve).
// Runs of 16 neighbours are searched only if the circle round them comes nearer than the first points of all the runs.
export function nearestTo(points) {
  const runs = [];
  for (let from = 0; from < points.length; from += 32) {
    const to = Math.min(from + 32, points.length), x = points[from], z = points[from + 1];
    let radius = 0;
    for (let i = from; i < to; i += 2) radius = Math.max(radius, Math.hypot(points[i] - x, points[i + 1] - z));
    runs.push({ from, to, x, z, radius });
  }
  return (x, z) => {
    let best = Infinity;
    for (const r of runs) best = Math.min(best, (r.x - x) ** 2 + (r.z - z) ** 2);
    for (const r of runs) {
      if ((r.x - x) ** 2 + (r.z - z) ** 2 > (Math.sqrt(best) + r.radius) ** 2 + 1e-6) continue;
      for (let i = r.from; i < r.to; i += 2) best = Math.min(best, (points[i] - x) ** 2 + (points[i + 1] - z) ** 2);
    }
    return Math.sqrt(best);
  };
}
