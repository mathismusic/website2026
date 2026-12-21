"""Fingertip IK for a hand plan (the piano and typing clips, from tools/piano_hands.py and tools/typing_hands.py): from
a wrist position and five fingertip targets, the hand's orientation and each digit's joint angles, in the form
avatar.solve takes (an arm limb (tip, tip_dir, pole, palm) and fingers {digit: (a1, a2, a3, spread)}).

Plain numpy (no bpy), so it can be checked outside Blender. The hand's geometry comes from avatar.py's constants
(hand_model builds it there); everything is in the avatar's frame (Blender: Z-up, facing +Y), rotations as 3x3
matrices. The forward kinematics composes rotations exactly as avatar.solve does:
    finger:  bone k = R_hand . Rot(palm, spread) . Rot(axis, a1) ... Rot(axis, ak), along the finger's rest direction
    thumb:   metacarpal = R_hand . Rot(palm, spread) . Rot(oppose, a1); then Rot(bend, a2), Rot(bend, a3)
where R_hand is the hand bone's rotation from its rest pose (avatar.solve's delta) and palm, axis, oppose and bend
are rest-frame directions.
"""
import numpy as np

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
PLAN_DIGITS = {"1": "Thumb", "2": "Index", "3": "Middle", "4": "Ring", "5": "Little"}  # the plans' finger numbers
COUPLE = 0.67          # a finger's DIP flexes about 2/3 as far as its PIP
RELAXED = {"finger": (20.0, 30.0, 20.0), "thumb": (25.0, 15.0, 10.0)}  # deg: the shape the solver leans toward
# Joint ranges (deg), approximate adult active ranges (goniometry norms as I recall them, not checked against a source):
# finger MCP flexion to ~90 with a little hyperextension, PIP to ~110, DIP to ~80; thumb: opposition (palmar abduction
# at the CMC) to ~70, MCP flexion to ~60, IP flexion to ~80 (and both hyperextend a little, ~20-25 deg).
LIMITS = {"finger": ((-15, 95), (0, 110), (0, 80)), "thumb": ((-20, 70), (-20, 60), (-25, 80))}
# Sideways (about the palm's normal, either way from the rest direction, which already carries a relaxed spread):
# MCP abduction/adduction about 20-35 deg for the fingers (the index and little the most), the thumb's radial
# abduction/adduction at the CMC far more (~45 either way from its rest direction).
SPREAD_LIMIT = {"Thumb": 45.0, "Index": 30.0, "Middle": 20.0, "Ring": 20.0, "Little": 35.0}
LEAN = 2e-4            # m per deg: how hard the angles lean toward RELAXED (10 deg off costs 2 mm)


def rot(axis, deg):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.radians(deg)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def unit(v):
    return v / np.linalg.norm(v)


def frame(u, v):
    """Orthonormal basis (columns) with the first axis along u and the second along v made perpendicular to u."""
    u = unit(u)
    v = unit(v - (v @ u) * u)
    return np.column_stack([u, v, np.cross(u, v)])


def digit_chain(model, d, R_hand, wrist, a):
    """Joint positions (root, then the end of each bone; the last is the fingertip) of one digit."""
    m, (a1, a2, a3, spread) = model[d], a
    base = R_hand @ rot(model["palm"], spread)
    first, then = (m["oppose"], m["bend"]) if d == "Thumb" else (m["axis"], m["axis"])
    q1 = base @ rot(first, a1)
    q2 = q1 @ rot(then, a2)
    q3 = q2 @ rot(then, a3)
    p0 = wrist + R_hand @ m["root"]
    p1 = p0 + m["lengths"][0] * (q1 @ m["dir"])
    p2 = p1 + m["lengths"][1] * (q2 @ m["dir"])
    return [p0, p1, p2, p2 + m["lengths"][2] * (q3 @ m["dir"])]


def digit_tips(model, R_hand, wrist, angles):
    """World fingertip (end of the distal bone) of every digit, and each digit's joint positions."""
    joints = {d: digit_chain(model, d, R_hand, wrist, angles[d]) for d in DIGITS}
    return {d: j[-1] for d, j in joints.items()}, joints


def hand_rotation(model, forward, down, pitch=0.0, yaw=0.0, roll=0.0):
    """R_hand taking the rest hand to one whose axis points along `forward` and whose palm faces `down`, then turned
    by pitch (about the hand's side axis, + tips down), yaw (about `down`) and roll (about the hand axis), deg."""
    base = frame(forward, down) @ frame(model["axis_rest"], model["palm"]).T
    a = base @ model["axis_rest"]
    side = np.cross(a, unit(down))
    return rot(unit(down), yaw) @ rot(unit(side), pitch) @ rot(unit(a), roll) @ base


WRIST_FREE = 0.0095    # m: the solver shifts the wrist off its target by less than this (the plans' tests allow 1 cm)
IDLE_WEIGHT = 0.3      # an idle fingertip leans this loosely toward its hover target ...
THUMB_IDLE = 3.0       # ... an idle thumb closer (its resting place: the space bar, or tucked in by the keys) ...
CLEARANCE = 0.006      # ... and both are kept this far above the floor (the key tops under them)
FLOOR_WEIGHT = 10.0    # per metre below the floor: far stronger than any pull toward a target
HOLD = 5e-4            # m per deg: in the exact pass the hand (and each idle digit) keeps the first pass's angles
HAND = 6               # leading parameters: the hand's (pitch, yaw, roll) and the wrist's shift (x, y, z)


def _digit_residuals(model, d, R, wrist, a, target, pressed, floor, idle_weight=IDLE_WEIGHT, hold=None):
    """One digit's residuals: its tip to the target, the lean toward a relaxed shape, joint limits, staying above the
    floor (an idle digit's tip and last joint; a pressing digit's knuckles, so it can't hook through the keys), and
    in the exact pass an idle digit holding its first-pass angles."""
    kind = "thumb" if d == "Thumb" else "finger"
    chain = digit_chain(model, d, R, wrist, a)
    tip = chain[-1]
    res = list((1.0 if pressed else idle_weight * (THUMB_IDLE if d == "Thumb" else 1.0)) * (tip - target))
    res += [LEAN * (a[i] - RELAXED[kind][i]) for i in range(3)] + [LEAN * a[3]]
    if kind == "finger":
        res.append(5 * LEAN * (a[2] - COUPLE * a[1]))
    res += [0.01 * max(0.0, lo - a[i]) + 0.01 * max(0.0, a[i] - hi) for i, (lo, hi) in enumerate(LIMITS[kind])]
    res.append(0.01 * max(0.0, abs(a[3]) - SPREAD_LIMIT[d]))
    if floor is not None:  # a pressing digit's knuckles just clear the keys; an idle digit's tip and last joint by CLEARANCE
        above, clear = (chain[1:3], 0.0) if pressed else (chain[-2:], CLEARANCE)
        res += [FLOOR_WEIGHT * max(0.0, floor(p) + clear - p[2]) for p in above]
    if hold is not None and not pressed:
        res += list(HOLD * (a - hold))
    return np.array(res)


def _hand_pose(model, x, wrist, forward, down):
    """R_hand, and the wrist shifted by x[3:6] squashed to within WRIST_FREE (about x[3:6] itself when small)."""
    v = x[3:6] / WRIST_FREE
    return hand_rotation(model, forward, down, *x[:3]), wrist + WRIST_FREE * v / np.sqrt(1 + v @ v)


def _hand_residuals(x, hold=None):
    """Keep the hand near its base orientation and the wrist near its target; in the exact pass, also
    near the first pass's orientation (so the idle digits placed afterwards are still where that pass put them)."""
    res = [2 * LEAN * v for v in x[:3]] + list(0.3 * x[3:6])
    if hold is not None:
        res += list(HOLD * (x[:3] - hold[:3]))
    return np.array(res)


def solve_hand(model, wrist, targets, pressed, forward, down, x0=None, iterations=30, floor=None, idle=IDLE_WEIGHT,
               hold=None):
    """Levenberg-Marquardt over the hand's (pitch, yaw, roll), the wrist's shift and each digit's (a1, a2, a3,
    spread), starting at x0 (the previous frame's answer, for smooth motion). A digit's parameters only move its own
    residuals, so the Jacobian is filled block by block. Returns (x, R_hand, wrist used, angles, tips)."""
    if x0 is None:
        x0 = np.concatenate([np.zeros(HAND), *[[*RELAXED["thumb" if d == "Thumb" else "finger"], 0] for d in DIGITS]])
    x, lam = np.array(x0, float), 1e-3
    sl = {d: slice(HAND + 4 * i, HAND + 4 * i + 4) for i, d in enumerate(DIGITS)}
    held = lambda d: None if hold is None else hold[sl[d]]  # noqa: E731

    def residuals(v):
        R, w = _hand_pose(model, v, wrist, forward, down)
        parts = [_digit_residuals(model, d, R, w, v[sl[d]], targets[d], pressed[d], floor, idle, held(d)) for d in DIGITS]
        return np.concatenate(parts + [_hand_residuals(v, hold)]), [len(p) for p in parts]

    r, sizes = residuals(x)
    for _ in range(iterations):
        J = np.zeros((len(r), len(x)))
        eps = 1e-3
        for j in range(HAND):  # the hand moves everything
            dx = np.zeros(len(x))
            dx[j] = eps
            J[:, j] = (residuals(x + dx)[0] - r) / eps
        R, w = _hand_pose(model, x, wrist, forward, down)
        row = 0
        for d, n in zip(DIGITS, sizes):
            base = r[row:row + n]
            for j in range(sl[d].start, sl[d].stop):
                a = x[sl[d]].copy()
                a[j - sl[d].start] += eps
                J[row:row + n, j] = (_digit_residuals(model, d, R, w, a, targets[d], pressed[d], floor, idle, held(d)) - base) / eps
            row += n
        H, g = J.T @ J, J.T @ r
        step = np.zeros(len(x))
        while lam < 1e6:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            r_new, _ = residuals(x + step)
            if r_new @ r_new < r @ r:
                x, r, lam = x + step, r_new, max(lam / 3, 1e-7)
                break
            lam *= 4
        if np.abs(step).max() < 1e-3 or lam >= 1e6:
            break
    R, w = _hand_pose(model, x, wrist, forward, down)
    angles = {d: x[sl[d]] for d in DIGITS}
    return x, R, w, angles, digit_tips(model, R, w, angles)[0]


# ---------------------------------------------------------------- driving it from a hand plan
def gltf_to_blender(p):
    """A point in a scene's glTF frame (Y-up) -> the same point in Blender's (Z-up)."""
    x, y, z = p
    return np.array([x, -z, y])


def plan_frame(plan, hand, k):
    """The plan's wrist, fingertip targets and pressed flags for one hand ('L'/'R') at plan sample k, in Blender's
    frame. Plan format: {"hands": {hand: {"wrist": [[x, y, z]], "tips": {"1".."5": [[x, y, z, pressed]]}}}}, glTF."""
    h = plan["hands"][hand]
    tips = {PLAN_DIGITS[f]: h["tips"][f][k] for f in PLAN_DIGITS}
    return (gltf_to_blender(h["wrist"][k]), {d: gltf_to_blender(v[:3]) for d, v in tips.items()},
            {d: bool(v[3]) for d, v in tips.items()})


STARTS = [(pitch, yaw, roll) for yaw in (-25, 0, 25) for pitch in (-15, 0, 15) for roll in (-15, 0, 15)]
TOLERANCE = 0.001  # m: a pressing tip further than this from its target after the warm start tries the other starts
IDLE_STRAY = 0.035  # m: ... as does an idle tip further than this from its hover target (or sunk into the keys)


def place_idle(model, d, R, wrist, a, target, floor, iterations=40):
    """An idle digit's angles with the hand fixed: its tip as near its hover target as its joints allow, the lean
    toward a relaxed shape, and its tip and last joint CLEARANCE above the keys. Levenberg-Marquardt over its 4
    angles, from where it was and from its relaxed shape (a straight finger reaching past its target can't curl back
    without first dipping into the keys); the better result wins."""
    f = lambda v: _digit_residuals(model, d, R, wrist, v, target, False, floor, idle_weight=0.3)  # noqa: E731
    relaxed = [*RELAXED["thumb" if d == "Thumb" else "finger"], 0.0]
    return min((_descend(f, a0, iterations) for a0 in (a, relaxed)), key=lambda v: f(v) @ f(v))


def _descend(f, a, iterations):
    a, lam = np.array(a, float), 1e-3
    r = f(a)
    for _ in range(iterations):
        J = np.column_stack([(f(a + 1e-3 * np.eye(4)[j]) - r) / 1e-3 for j in range(4)])
        H, g = J.T @ J, J.T @ r
        step = np.zeros(4)
        while lam < 1e6:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            r_new = f(a + step)
            if r_new @ r_new < r @ r:
                a, r, lam = a + step, r_new, max(lam / 3, 1e-7)
                break
            lam *= 4
        if np.abs(step).max() < 1e-3 or lam >= 1e6:
            break
    return a


def solve_frame(model, wrist, targets, pressed, forward, down, x0, floor):
    """One sample, in three passes: the whole hand leaning toward the relaxed shape (a good basin); then the hand and
    the pressing digits alone, barely leaning, so the pressing tips land exactly (idle digits can't hold them off); then
    each idle digit placed on its own with the hand fixed (place_idle). Starts from x0 (the previous sample's answer);
    if a pressing tip still misses (or an idle one sinks into the keys or strays), also from each of STARTS (the hand
    turned other ways) and keeps the best."""
    global LEAN
    lean = LEAN
    sl = {d: slice(HAND + 4 * i, HAND + 4 * i + 4) for i, d in enumerate(DIGITS)}

    def attempt(x):
        global LEAN
        try:
            LEAN = lean
            x, *_ = solve_hand(model, wrist, targets, pressed, forward, down, x0=x, iterations=15, floor=floor)
            LEAN = lean / 20
            x, R, w, angles, tips = solve_hand(model, wrist, targets, pressed, forward, down, x0=x, iterations=40,
                                               floor=floor, idle=0.0, hold=x.copy())
        finally:
            LEAN = lean
        x = x.copy()
        for d in DIGITS:
            if not pressed[d]:
                x[sl[d]] = place_idle(model, d, R, w, x[sl[d]], targets[d], floor)
        angles = {d: x[sl[d]] for d in DIGITS}
        tips = digit_tips(model, R, w, angles)[0]
        # how badly it misses: a pressing tip off its target; and (second) an idle one sunk under its clearance or
        # astray from its hover target
        miss = max([np.linalg.norm(tips[d] - targets[d]) for d in DIGITS if pressed[d]], default=0.0)
        astray = max([max(np.linalg.norm(tips[d] - targets[d]) - IDLE_STRAY,
                          (floor(tips[d]) + CLEARANCE - 0.002 - tips[d][2]) if floor is not None else 0.0)
                      for d in DIGITS if not pressed[d]], default=0.0)
        return (max(miss, TOLERANCE), astray), miss, x, R, w, angles, tips

    best = attempt(x0)
    if best[0] > (TOLERANCE, TOLERANCE):  # pressing tips first, then the idle ones
        for turn in STARTS:
            x = np.concatenate([turn, np.zeros(3), *[[*RELAXED["thumb" if d == "Thumb" else "finger"], 0] for d in DIGITS]])
            trial = attempt(x)
            if trial[0] < best[0]:
                best = trial
            if best[0] <= (TOLERANCE, TOLERANCE):
                break
    return best[1:]


def solve_plan(model, plan, hand, samples, forward, down, floor=None):
    """Solve every listed plan sample in order, each starting from the previous answer (solve_frame). `floor(point)`
    gives the key-top height under a point (Blender frame), which idle fingertips stay above. Returns per sample
    (wrist used, R_hand, angles, tips, targets, pressed)."""
    out, x = [], None
    for k in samples:
        wrist, targets, pressed = plan_frame(plan, hand, k)
        _, x, R, w, angles, tips = solve_frame(model, wrist, targets, pressed, forward, down, x, floor)
        out.append((w, R, {d: a.copy() for d, a in angles.items()}, tips, targets, pressed))
    return out
