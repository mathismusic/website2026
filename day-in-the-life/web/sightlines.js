// What the forest must not hide. A sightline is a segment from the rider's eye to something the ride shows them,
// [ax, ay, az, bx, by, bz] (Y-up, metres). A plant standing at plan position (x, z), reaching `radius` sideways and
// `top` high, blocks it if the segment passes within `radius` of its trunk in plan view while still below its top
// there. Pure (no three.js), so tests/sightlines.test.mjs can check it directly.
export function blocksSight(lines, x, z, radius, top) {
  for (const [ax, ay, az, bx, by, bz] of lines) {
    const dx = bx - ax, dz = bz - az, len2 = dx * dx + dz * dz;
    const s = len2 > 0 ? Math.min(1, Math.max(0, ((x - ax) * dx + (z - az) * dz) / len2)) : 0; // closest point in plan
    const px = ax + s * dx - x, pz = az + s * dz - z;
    if (px * px + pz * pz < radius * radius && ay + s * (by - ay) < top) return true;
  }
  return false;
}

// Plan distance from (x, z) to the nearest of `points` (a flat [x0, z0, x1, z1, ...] array).
export function nearestDistance(points, x, z) {
  let best = Infinity;
  for (let i = 0; i < points.length; i += 2) best = Math.min(best, (points[i] - x) ** 2 + (points[i + 1] - z) ** 2);
  return Math.sqrt(best);
}
