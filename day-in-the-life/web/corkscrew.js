// The corkscrew: the track winds once around a horizontal axis while the car travels along it, rolling right over.
// Entered at `from` heading towards -x; the axis runs `radius` above the entry. The roll eases in and out, and the
// car's up always points at the axis, so a rider whose head is about on the axis stays put while the world turns.
const ease = (u) => u * u * (3 - 2 * u);

export function corkscrew({ from: [x, y, z], length, radius }, u) { // u: 0 at the entry, 1 at the exit
  const roll = 2 * Math.PI * ease(u), c = Math.cos(roll), s = Math.sin(roll);
  return { p: [x - length * u, y + radius * (1 - c), z - radius * s], up: [0, c, s] };
}
