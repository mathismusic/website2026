// Coaster physics along a fixed track: one degree of freedom (distance s along the rails), so
// Newton's second law along the tangent is the whole story. No three.js here, so node can test it.
//
//   m dv/dt = -m g sin(pitch) - 1/2 rho CdA v^2 - mu N + F_drive
//
// integrated in distance with q = v^2/2 (kinetic energy per kg), since dq/ds = dv/dt:
//   dq/ds = -g dy/ds - (rho CdA / m) q - mu N/m + a_drive
//
// Inputs are arrays over N+1 arc-length samples of a CLOSED track (sample N is sample 0 again):
//   ds          sample spacing (m)
//   y[i]        rail height (m)
//   tangent[i]  unit tangent {x, y, z}                       (pitch: sin = tangent.y)
//   curvature[i] dT/ds {x, y, z}, points to the centre of the bend, magnitude 1/radius
//   zones       [{ kind: 'lift' | 'brake' | 'booster', from, to, speed, maxAccel, dwell }]
//               sample indices; a zone covers segments from..to-1 and may wrap past N. `dwell` (s,
//               optional) holds the car at the zone's end without changing its speed: the chain
//               pausing with the car at the top of the lift, say. It only adds time.
//   bank[i]     optional cart roll (rad), same sign as main.js (up = up0 cos + right0 sin)
//   params      { mass, mu, cdA, rho, g, start, v0 }; start defaults to the end of the first
//               lift (where the chain hands over at chain speed), v0 to that lift's speed

const DEFAULTS = { mass: 300, mu: 0.005, cdA: 0.6, rho: 1.2, g: 9.81 };
const V_STALL = 0.05; // m/s: below this the car has effectively stopped

const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;

function zoneAt(zones, i, N) {
  return zones.find((z) => (i - z.from + N) % N < (z.to - z.from + N) % N);
}

// Wheel load per kg: the rails supply everything perpendicular to the tangent that the motion
// needs, |v^2 kappa + g y_perp| with y_perp = y_hat - sin(pitch) T. Expanded so only the
// tangent's y and the curvature are needed (kappa is perpendicular to T). We use the full
// magnitude: the cart is banked, so this is the load on the wheels whatever its direction.
function wheelLoad(q, g, slope, k) {
  const v2 = 2 * q;
  return Math.sqrt(Math.max(0, g * g * (1 - slope * slope) + 2 * g * v2 * k.y + v2 * v2 * dot(k, k)));
}

// Drives act after the free (gravity + losses) step, changing q by at most maxAccel * ds:
//   lift (chain):  a positive drive. A hooked car moves at chain speed whatever the slope (the motor
//                  supplies the force against gravity); a slower car is picked up, its speed rising at
//                  maxAccel from where it was (not from after gravity); a faster car coasts.
//   brake:         can only slow, down to its target.
//   booster (tyre drive): pushes or holds back toward its target.
function drive(zone, qPrev, qFree, ds) {
  if (!zone) return qFree;
  const qTarget = zone.speed ** 2 / 2, step = (zone.maxAccel ?? Infinity) * ds;
  if (zone.kind === 'lift') return Math.max(qFree, Math.min(qTarget, qPrev + step));
  if (zone.kind === 'brake') return qFree > qTarget ? Math.max(qTarget, qFree - step) : qFree;
  return Math.min(Math.max(qTarget, qFree - step), qFree + step);
}

export function simulateRide({ ds, y, tangent, curvature, zones, bank, params = {} }) {
  const p = { ...DEFAULTS, ...params };
  const N = y.length - 1;
  const lift = zones.find((z) => z.kind === 'lift');
  const start = p.start ?? lift?.to ?? 0;
  const q0 = (p.v0 ?? lift?.speed) ** 2 / 2;
  const qStall = V_STALL ** 2 / 2;
  const losses = (q, i) => (p.rho * p.cdA / p.mass) * q + p.mu * wheelLoad(q, p.g, tangent[i].y, curvature[i]);

  // Integrate once around from `start`; ledger entries are cumulative from there (J).
  const q = new Array(N + 1), lossCum = new Array(N + 1), driveCum = new Array(N + 1);
  const driveByKind = { lift: 0, brake: 0, booster: 0 };
  let stall = null, stallInjected = 0, run = null; // run: the current stretch where the car can't make it
  q[start] = q0; lossCum[start] = 0; driveCum[start] = 0;
  let qi = q0, loss = 0, work = 0;
  for (let k = 0; k < N; k++) {
    const i = (start + k) % N, j = (i + 1) % N;
    const dyg = p.g * (y[j] - y[i]); // exact potential change, so the energy ledger closes exactly
    const l1 = losses(qi, i);
    const l2 = losses(Math.max(qi - dyg - ds * l1, 0), j); // Heun: losses at the predicted end
    const lossStep = ds * (l1 + l2) / 2;
    const qFree = qi - dyg - lossStep;
    const zone = zoneAt(zones, i, N);
    let qNext = drive(zone, qi, qFree, ds);
    if (zone) driveByKind[zone.kind] += p.mass * (qNext - qFree);
    if (qNext < qStall) {
      // Keep the car crawling, and add up the energy that took: over a stalled stretch, that energy
      // divided by g is how much lower the hill would have to be for the car to get over it.
      run ??= { index: j, shortfall: 0 };
      run.shortfall += (qStall - qNext) / p.g;
      if (!stall || run.shortfall > stall.shortfall) stall = { ...run };
      stallInjected += p.mass * (qStall - qNext);
      qNext = qStall;
    } else run = null;
    loss += p.mass * lossStep;
    work += p.mass * (qNext - qFree);
    qi = qNext;
    if (j !== start) { q[j] = qi; lossCum[j] = loss; driveCum[j] = work; }
  }
  const closure = Math.sqrt(2 * qi) - Math.sqrt(2 * q0); // arrival speed back at `start` vs v0: ~0 if the lift resets it
  q[N] = q[0]; lossCum[N] = lossCum[0]; driveCum[N] = driveCum[0];

  const v = q.map((x) => Math.sqrt(2 * x));
  const dwell = new Array(N).fill(0);
  for (const z of zones) if (z.dwell) dwell[z.to % N] += z.dwell;
  const t = [0];
  for (let i = 0; i < N; i++) t.push(t[i] + dwell[i] + ds * (1 / v[i] + 1 / v[i + 1]) / 2);

  // Energy ledger, per sample, relative to the start: KE + PE must equal E0 - losses + drive work.
  const E0 = p.mass * (q0 + p.g * y[start]);
  let ledgerError = 0;
  for (let i = 0; i < N; i++) {
    const E = p.mass * (q[i] + p.g * y[i]);
    ledgerError = Math.max(ledgerError, Math.abs(E - (E0 - lossCum[i] + driveCum[i])) / E0);
  }

  // Felt G = (acceleration - gravity) / g, split along the track and across it. a_t = dq/ds.
  const gLongitudinal = [], gVerticalFlat = [], gLateralFlat = [], bankZeroLateral = [], gVertical = [], gLateral = [];
  for (let i = 0; i <= N; i++) {
    const T = tangent[i], k = curvature[i], v2 = v[i] ** 2;
    const at = (q[(i + 1) % N] - q[(i - 1 + N) % N]) / (2 * ds);
    const right0 = { x: -T.z, y: 0, z: T.x }; // T x y_hat, horizontal
    const rn = Math.hypot(right0.x, right0.z) || 1;
    right0.x /= rn; right0.z /= rn;
    const up0 = { x: right0.y * T.z - right0.z * T.y, y: right0.z * T.x - right0.x * T.z, z: right0.x * T.y - right0.y * T.x };
    const P = { x: v2 * k.x, y: v2 * k.y + p.g, z: v2 * k.z }; // v^2 kappa + g y_hat; projections drop its T part
    const vert = dot(P, up0) / p.g, lat = dot(P, right0) / p.g;
    gLongitudinal.push(at / p.g + T.y);
    gVerticalFlat.push(vert);
    gLateralFlat.push(lat);
    bankZeroLateral.push(Math.atan2(lat, vert));
    const phi = bank ? bank[i] : 0;
    gVertical.push(vert * Math.cos(phi) + lat * Math.sin(phi));
    gLateral.push(lat * Math.cos(phi) - vert * Math.sin(phi));
  }

  return {
    v, t, lap: t[N], minSpeed: Math.min(...v), maxSpeed: Math.max(...v), stall, closure,
    energy: { start: E0, lossPerLap: loss, drivePerLap: work, driveByKind, stallInjected, ledgerError, lossCum, driveCum, startIndex: start },
    gLongitudinal, gVertical, gLateral, gVerticalFlat, gLateralFlat, bankZeroLateral,
  };
}
