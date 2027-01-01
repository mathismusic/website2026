// The lie of the land, as plain functions of plan position (x, z): the river's channel, gentle humps in the forest floor that grow
// into low hills further out, and flat ground wherever the ride, the trail or a scene needs it.
export const WATER_LEVEL = -0.14; // m
export const CHANNEL = 1.5;       // m from the river's centreline to the water's edge
const BANK = 1.1;                 // m of bank from there up to the forest floor
const DEPTH = 0.45;               // m of water in the middle

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// Smooth 2D noise in [-1, 1].
function lattice(ix, iz) { const h = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453; return 2 * (h - Math.floor(h)) - 1; }
export function noise(x, z) {
  const ix = Math.floor(x), iz = Math.floor(z), fx = smooth(0, 1, x - ix), fz = smooth(0, 1, z - iz);
  const a = lattice(ix, iz), b = lattice(ix + 1, iz), c = lattice(ix, iz + 1), d = lattice(ix + 1, iz + 1);
  return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz;
}

// Height of the ground `river` m from the river's centreline and `clear` m from anything that needs it flat.
export function height(x, z, river, clear) {
  const humps = 0.13 * noise(x / 3.1, z / 3.1) + 0.05 * noise(x / 1.1, z / 1.1), hills = 1.7 * (0.8 + noise(x / 17, z / 17));
  const floor = (smooth(0.6, 4, clear) * humps + smooth(7, 34, clear) * hills) * smooth(CHANNEL, CHANNEL + 5, river);
  if (river > CHANNEL + BANK) return floor;
  if (river > CHANNEL) return WATER_LEVEL + (floor - WATER_LEVEL) * smooth(CHANNEL - 0.5, CHANNEL + BANK, river);
  const mid = 1 - (river / CHANNEL) ** 2;
  return WATER_LEVEL + (floor - WATER_LEVEL) * smooth(CHANNEL - 0.5, CHANNEL + BANK, river) - DEPTH * mid;
}
