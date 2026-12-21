"""Which finger plays each of Krishna's notes, and where each hand is, for the avatar's piano clip.

Input:  web/assets/piano_notes.json (the transcribed passage; each note already given a hand, split at middle C)
        web/assets/piano.glb (the key layout: every key's position, top and front edge)
Output: web/assets/piano_keys.json, the key presses the page plays: the notes a finger plays, released when it lifts;
        blender/piano_hands.json, which the Blender IK solve reads to bake the 'piano' clip:
        per note its hand and finger (or that no hand can reach it), and at FPS samples each wrist's position and
        each fingertip's target. A finger playing a note is on that key's contact point, pressed down with it.

    python tools/piano_hands.py        (dayinlife env: numpy + pygltflib)

Piano frame (glTF, Y-up): keys run along x (low notes at -x), the player sits at +z, key fronts at z ~ 0.
"""
import itertools
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "web" / "assets" / "piano_notes.json"
PIANO = ROOT / "web" / "assets" / "piano.glb"
OUT = ROOT / "blender" / "piano_hands.json"
OUT_KEYS = ROOT / "web" / "assets" / "piano_keys.json"

FPS = 60
CHORD = 0.07          # s: notes starting this close together are one hand position (a slightly rolled chord too)
REACH = 0.175         # m: thumb to little finger across one chord, more than an octave (0.1645): as far as the thumb's
                      # and little finger's sideways ranges (SPREAD below) reach from one wrist
WHITE = 0.0235        # m: white-key pitch; a relaxed hand rests one finger per white key
LEAD = 0.08           # s: a hand arrives this long before it strikes
MOVE = 0.25           # s: longest time a hand takes to shift to its next position
MIN_MOVE = 0.06       # s: shortest shift (a leap squeezed between close strikes)
PRESS = 0.010         # m: a key's dip at its front edge
STRIKE = 0.03         # s: time for a finger to push the key down
HOVER = 0.012         # m: idle fingertips this far above the black keys' tops
CONTACT = 0.04        # m: fingers strike this far behind a key's front edge
WHITE_IN = 0.02       # m: ... and a white key this much further in when the hand also holds a black key
# The wrist (over the middle finger) relative to the chord's contact points (their mean, so a chord on black keys
# brings the hand further in and up): where the avatar's hand plays with every digit reaching its key in a pianist's
# curved shape, the thumb included, and wide enough for an octave (blender/hand_ik.py with adult joint ranges).
WRIST_BACK, WRIST_UP = 0.10, 0.05
# How far each fingertip reaches from the wrist with the wrist there, measured with the IK (to 1 mm, the hand turned at
# most 15 deg) and narrowed 5 mm: sideways (m, positive towards the little finger) and forward of the chord's contact
# depth (towards the piano; the thumb and little finger reach least). A held key is let go once it leaves either range,
# and the fingering avoids a press outside them.
SPREAD = {1: (-0.095, 0.01), 2: (-0.09, -0.01), 3: (-0.055, 0.02), 4: (-0.01, 0.04), 5: (-0.005, 0.08)}
FORWARD = {1: (-0.045, 0.025), 2: (-0.045, 0.08), 3: (-0.05, 0.08), 4: (-0.055, 0.065), 5: (-0.04, 0.03)}
# The widest two fingers of one hand can spread across a chord, key centre to key centre, both pressing (m): measured
# with the IK the same way (to 1 mm, the other fingers hovering), less 3 mm. The thumb spreads far from every finger;
# the middle fingers hardly spread from each other.
PAIR_SPAN = {(1, 2): 0.107, (1, 3): 0.157, (1, 4): 0.192, (1, 5): 0.197, (2, 3): 0.036, (2, 4): 0.059, (2, 5): 0.128,
             (3, 4): 0.031, (3, 5): 0.139, (4, 5): 0.107}
WIDE = 0.15           # m: a hand spread this wide (an octave) can't also reach in for a black key with an inner finger
                      # (the IK reaches 1-3 cm in at most; a black key's contact is 5.5 cm in from a white key's)
W_RANGE = 1000.0      # fingering cost per metre a press falls outside its finger's range (near enough a hard limit)
W_TRAVEL, W_STRETCH, W_THUMB_BLACK, W_REPEAT, W_BUSY = 1.0, 2.0, 0.02, 0.05, 0.5  # fingering costs (m-equivalent)
GAP = 0.035           # m: an idle fingertip keeps at least this far sideways from the other hand's fingertips
REGRIP = 0.03         # s: a finger still holding a key lets go this long before it has to strike again


def read_keys(path=PIANO):
    """Every key's x centre, top height, front edge and contact point, read from the piano model."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + n])
    blob = data[20 + n + 8:]

    def positions(mesh):
        out = []
        for prim in gltf["meshes"][mesh]["primitives"]:
            acc = gltf["accessors"][prim["attributes"]["POSITION"]]
            view = gltf["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride", 12)
            raw = np.frombuffer(blob, np.uint8, acc["count"] * stride, start).reshape(-1, stride)
            out.append(raw[:, :12].copy().view(np.float32).reshape(-1, 3))
        return np.concatenate(out)

    nodes = {nd.get("name"): nd for nd in gltf["nodes"]}
    base = np.array(nodes["keys"].get("translation", [0, 0, 0]))
    keys = {}
    for midi in range(21, 109):
        nd = nodes[f"key_{midi}"]
        p = positions(nd["mesh"]) + np.array(nd.get("translation", [0, 0, 0])) + base
        front, top = p[:, 2].max(), p[:, 1].max()
        keys[midi] = {"x": float((p[:, 0].min() + p[:, 0].max()) / 2), "top": float(top), "front": float(front),
                      "black": midi % 12 in (1, 3, 6, 8, 10), "length": float(front - p[:, 2].min())}
        keys[midi]["contact"] = [keys[midi]["x"], keys[midi]["top"], keys[midi]["front"] - CONTACT]
    return keys


def finger_offsets(hand):
    """x offset of each finger (1 = thumb ... 5 = little) from the thumb, in a relaxed hand."""
    sign = 1 if hand == "R" else -1
    return {f: sign * (f - 1) * WHITE for f in range(1, 6)}


def events(notes):
    """Notes grouped into strikes: (onset, [note indices]), in time order. None entries (another hand's) are skipped."""
    order = sorted((i for i in range(len(notes)) if notes[i] is not None), key=lambda i: notes[i][0])
    out = []
    for i in order:
        if out and notes[i][0] - out[-1][0] < CHORD:
            out[-1][1].append(i)
        else:
            out.append((notes[i][0], [i]))
    return out


def split_reach(notes, hands, keys):
    """A strike one hand can't span (wider than REACH) keeps the notes a hand can reach from its outer note (the
    melody end: top for the right hand, bottom for the left); the rest go to the other hand if that hand is free and
    can reach them, else are marked unplayable (None). A key transcribed twice in one strike is played once."""
    hands = list(hands)
    for hand, other in (("R", "L"), ("L", "R")):
        for t, idx in events([n if h == hand else None for n, h in zip(notes, hands)]):
            seen = set()
            for i in idx:
                if notes[i][2] in seen:
                    hands[i] = None
                seen.add(notes[i][2])
            idx = [i for i in idx if hands[i] is not None]
            if len(idx) < 2:
                continue
            xs = {i: keys[notes[i][2]]["x"] for i in idx}
            outer = max(xs.values()) if hand == "R" else min(xs.values())
            far = [i for i in idx if abs(xs[i] - outer) > REACH]
            other_busy = any(h == other and abs(n[0] - t) < CHORD for n, h in zip(notes, hands))
            for i in far:
                hands[i] = other if not other_busy else None
    return hands


def finger_strikes(notes, hand, keys):
    """Fingering by dynamic programming over this hand's strikes: each strike's notes, in pitch order, get distinct
    fingers in order (right hand: higher note, higher finger; left hand: higher note, lower finger). The cost is the
    hand's travel between strikes (how far the thumb's resting place moves), how far a chord bends the hand away from
    its relaxed shape, a thumb on a black key, the same finger striking a different key straight after, and (much
    dearer) a finger whose previous note is still sounding."""
    off = finger_offsets(hand)
    strikes = events(notes)
    pitch_order = (lambda ids: sorted(ids, key=lambda i: notes[i][2])) if hand == "R" else (lambda ids: sorted(ids, key=lambda i: -notes[i][2]))
    layers = []
    for t, idx in strikes:
        ids = pitch_order(idx)
        options = []
        for fingers in itertools.combinations(range(1, 6), len(ids)):
            anchors = [keys[notes[i][2]]["x"] - off[f] for i, f in zip(ids, fingers)]
            anchor = float(np.mean(anchors))
            cost = W_STRETCH * sum(abs(a - anchor) for a in anchors)
            # The wrist (over the middle finger) where the relaxed shape puts it, moved as little as needed to bring every
            # finger of the chord within its sideways range, if any wrist position can.
            delta = 2 * (off[2] - off[1])
            sign = 1 if hand == "R" else -1
            band = [(keys[notes[i][2]]["x"] - sign * SPREAD[f][1], keys[notes[i][2]]["x"] - sign * SPREAD[f][0]) for i, f in zip(ids, fingers)]
            lo_c, hi_c = max(min(b) for b in band), min(max(b) for b in band)
            centre = anchor + delta
            if lo_c <= hi_c:
                centre = min(max(centre, lo_c), hi_c)
                anchor = centre - delta
            depth = float(np.mean([keys[notes[i][2]]["contact"][2] for i in ids]))  # the chord's contact depth
            rise = float(np.mean([keys[notes[i][2]]["top"] for i in ids]))
            for i, f in zip(ids, fingers):
                lo, hi = SPREAD[f]
                side = (keys[notes[i][2]]["x"] - centre) * (1 if hand == "R" else -1)
                cost += W_RANGE * max(0.0, lo - side, side - hi)
                lo, hi = FORWARD[f]
                ahead = depth - keys[notes[i][2]]["contact"][2]  # towards the piano is -z
                cost += W_RANGE * max(0.0, lo - ahead, ahead - hi)
            for (i, f), (j, g) in itertools.combinations(zip(ids, fingers), 2):
                spread = abs(keys[notes[i][2]]["x"] - keys[notes[j][2]]["x"])
                cost += W_RANGE * max(0.0, spread - PAIR_SPAN[min(f, g), max(f, g)])
            cost += W_THUMB_BLACK * sum(f == 1 and keys[notes[i][2]]["black"] for i, f in zip(ids, fingers))
            options.append({"ids": ids, "fingers": fingers, "anchor": anchor, "depth": depth, "rise": rise, "cost": cost})
        layers.append(options)
    best = [[o["cost"] for o in layers[0]]] if layers else []
    back = []
    for k in range(1, len(layers)):
        row, ptr = [], []
        for o in layers[k]:
            costs = []
            for j, p in enumerate(layers[k - 1]):
                c = best[k - 1][j] + W_TRAVEL * abs(o["anchor"] - p["anchor"]) + o["cost"]
                for i, f in zip(o["ids"], o["fingers"]):  # the same finger, a different key, straight after (or still held)
                    for pi, pf in zip(p["ids"], p["fingers"]):
                        if f == pf and notes[i][2] != notes[pi][2]:
                            c += W_BUSY if notes[pi][1] > notes[i][0] else W_REPEAT
                costs.append(c)
            j = int(np.argmin(costs))
            row.append(costs[j])
            ptr.append(j)
        best.append(row)
        back.append(ptr)
    choice = [int(np.argmin(best[-1]))] if best else []
    for ptr in reversed(back):
        choice.insert(0, ptr[choice[0]])
    return [(strikes[k][0], layers[k][c]) for k, c in enumerate(choice)]


def out_of_reach(strike, hand, keys, notes, slack=0.005):
    """The note of a fingered strike this hand can least play with that fingering, or None if it can play them all
    (within `slack`): a finger outside its sideways or forward range from the strike's wrist, the inner finger of a
    pair spread wider than PAIR_SPAN (the outer finger's note is the melody or the bass), or an inner finger on a black
    key in a chord WIDE or wider. The worst miss goes first."""
    sign = 1 if hand == "R" else -1
    centre = strike["anchor"] + sign * 2 * WHITE  # the wrist, over the middle finger
    miss = {}
    for i, f in zip(strike["ids"], strike["fingers"]):
        k = keys[notes[i][2]]
        side, ahead = (k["x"] - centre) * sign, strike["depth"] - k["contact"][2]
        miss[i] = max(SPREAD[f][0] - side, side - SPREAD[f][1], FORWARD[f][0] - ahead, ahead - FORWARD[f][1], 0.0)
    for (i, f), (j, g) in itertools.combinations(zip(strike["ids"], strike["fingers"]), 2):
        over = abs(keys[notes[i][2]]["x"] - keys[notes[j][2]]["x"]) - PAIR_SPAN[min(f, g), max(f, g)]
        inner = i if abs(f - 3) < abs(g - 3) else j
        miss[inner] = max(miss[inner], over)
    xs = [keys[notes[i][2]]["x"] for i in strike["ids"]]
    if max(xs) - min(xs) >= WIDE:
        for i, f in zip(strike["ids"], strike["fingers"]):
            if f in (2, 3, 4) and keys[notes[i][2]]["black"]:
                miss[i] = max(miss[i], 1.0)
    worst = max(miss, key=miss.get)
    return worst if miss[worst] > slack else None


def tuck_idle_fingers(hands_out):
    """Where an idle fingertip would hover within GAP (sideways) of any fingertip of the other hand, as two thumbs
    near middle C do, it tucks in toward its own wrist by the difference: the hands keep clear of each other."""
    for hand, other in (("L", "R"), ("R", "L")):
        wrist = hands_out[hand]["wrist"]
        theirs = np.stack([v[:, 0] for v in hands_out[other]["tips"].values()], 1)
        for tip in hands_out[hand]["tips"].values():
            short = np.maximum(GAP - np.abs(theirs - tip[:, :1]).min(1), 0) * (tip[:, 3] == 0)
            tip[:, 0] += np.sign(wrist[:, 0] - tip[:, 0]) * np.minimum(short, np.abs(wrist[:, 0] - tip[:, 0]))


def smooth(a, b, s):
    s = min(max(s, 0.0), 1.0)
    return a + (b - a) * s * s * (3 - 2 * s)


def plan(notes_path=NOTES, piano_path=PIANO):
    data = json.loads(Path(notes_path).read_text())
    keys = read_keys(Path(piano_path))
    notes, duration = data["notes"], data["duration"]
    hands = split_reach(notes, data["hands"], keys)
    white_top = max(k["top"] for k in keys.values() if not k["black"])
    white_contact_z = max(k["front"] for k in keys.values() if not k["black"]) - CONTACT
    black_top = max(k["top"] for k in keys.values())
    t = np.arange(int(round(duration * FPS)) + 1) / FPS
    finger_of = [None] * len(notes)
    out = {"fps": FPS, "frames": len(t), "duration": duration, "hands": {}}
    for hand in ("L", "R"):
        while True:  # a note no fingering can reach is dropped (unplayable), one per strike, and the hand refingered
            mine = [n if h == hand else None for n, h in zip(notes, hands)]
            strikes = finger_strikes(mine, hand, keys)
            bad = [i for i in (out_of_reach(s, hand, keys, notes) for _, s in strikes) if i is not None]
            if not bad:
                break
            for i in bad:
                hands[i] = None
        for _, s in strikes:
            for i, f in zip(s["ids"], s["fingers"]):
                finger_of[i] = f
        off = finger_offsets(hand)
        home = -0.22 if hand == "L" else 0.11  # thumb x before the first strike (the model's hand_*_home empties)
        # The thumb's resting place over time: each strike's position is held from when the hand arrives until it has
        # struck; the hand then shifts to the next position, arriving LEAD before that strike (or as soon after its own
        # strike as it can, when the next one follows closely; strikes are at least CHORD apart).
        # The same for the chord's contact depth and key-top height, which place the wrist in and up for black keys.
        first = strikes[0][1] if strikes else {"anchor": home, "depth": white_contact_z, "rise": white_top}
        track = {}
        for key in ("anchor", "depth", "rise"):
            a = np.full(len(t), first[key])
            for k, (ts, s) in enumerate(strikes):
                if k + 1 == len(strikes):
                    a[t >= ts] = s[key]
                    continue
                tn, sn = strikes[k + 1]
                leave = max(ts + STRIKE, tn - LEAD - min(MOVE, 0.6 * (tn - ts)))
                arrive = max(tn - LEAD, min(leave + MIN_MOVE, tn))  # a quick leap may land right on the next onset
                hold = (t >= ts - LEAD if k == 0 else t >= ts) & (t < leave)
                a[hold] = s[key]
                move = (t >= leave) & (t < arrive)
                a[move] = [smooth(s[key], sn[key], (tj - leave) / (arrive - leave)) for tj in t[move]]
                a[(t >= arrive) & (t < tn)] = sn[key]
            track[key] = a
        anchor = track["anchor"]
        centre = anchor + (2 * WHITE if hand == "R" else -2 * WHITE)  # over the middle finger
        wrist = np.stack([centre, track["rise"] + WRIST_UP, track["depth"] + WRIST_BACK], 1)
        # Each fingered note's press: from its onset until its finger must strike again, the hand has moved it out of
        # that finger's reach, or a newer press by another finger would cross it or spread the hand wider than
        # PAIR_SPAN allows (the older key is let go; the pedal holds the sound).
        spans = {}
        for f in range(1, 6):
            mine_f = sorted((i for i in range(len(notes)) if hands[i] == hand and finger_of[i] == f), key=lambda i: notes[i][0])
            for n_, i in enumerate(mine_f):
                on, offt, midi, _ = notes[i]
                if n_ + 1 < len(mine_f):  # still holding a key when it must strike the next: let go just before
                    offt = min(offt, notes[mine_f[n_ + 1]][0] - REGRIP)
                k = keys[midi]
                span = (t >= on) & (t <= offt)
                lo, hi = SPREAD[f]
                side = (k["contact"][0] - wrist[:, 0]) * (1 if hand == "R" else -1)
                flo, fhi = FORWARD[f]
                ahead = (wrist[:, 2] - WRIST_BACK) - k["contact"][2]
                far = span & (t > on + STRIKE) & ((side < lo) | (side > hi) | (ahead < flo) | (ahead > fhi))
                if far.any():  # the hand has moved on: let go there
                    span &= t < t[np.argmax(far)]
                spans[i] = span
        sign = 1 if hand == "R" else -1
        for i, j in itertools.combinations(sorted(spans, key=lambda i: notes[i][0]), 2):  # i struck first
            (fi, xi), (fj, xj) = (finger_of[i], keys[notes[i][2]]["x"]), (finger_of[j], keys[notes[j][2]]["x"])
            crossed = (fi - fj) * (xi - xj) * sign < 0  # the fingers' order across the keys would be reversed
            if (spans[i] & spans[j]).any() and (crossed or abs(xi - xj) > PAIR_SPAN[min(fi, fj), max(fi, fj)] + 0.005):
                spans[i] &= t < notes[j][0]
        # A white key played while the same hand holds a black one is struck further in, between the black keys (as
        # pianists do), so the fingers on the two needn't stretch apart in depth as well.
        deep = {i: WHITE_IN * (not keys[notes[i][2]]["black"] and any(
            keys[notes[j][2]]["black"] and (spans[i] & spans[j]).any() for j in spans if j != i)) for i in spans}
        tips = {}
        release = {}
        for f in range(1, 6):
            # idle: hovering over its relaxed place in the hand, at the hand's chord depth, clear of the black keys
            tip = np.stack([anchor + off[f], np.full(len(t), black_top + HOVER), track["depth"]], 1)
            pressed = np.zeros(len(t), bool)
            for i in (i for i in spans if finger_of[i] == f):
                on, span, k = notes[i][0], spans[i], keys[notes[i][2]]
                release[i] = float(t[span].max()) if span.any() else on
                dip = PRESS * np.clip((t[span] - on) / STRIKE, 0, 1) * (k["length"] - CONTACT) / k["length"]
                tip[span] = [k["contact"][0], 0, k["contact"][2] - deep[i]]
                tip[span, 1] = k["top"] - dip
                pressed[span] = True
            tips[str(f)] = np.column_stack([tip, pressed])
        out["hands"][hand] = {"wrist": wrist, "tips": tips}
        for i, r in release.items():
            notes[i] = [notes[i][0], round(min(notes[i][1], r), 3), *notes[i][2:]]  # the key comes up with the finger
    tuck_idle_fingers(out["hands"])
    for h in out["hands"].values():
        h["wrist"] = np.round(h["wrist"], 5).tolist()
        h["tips"] = {f: np.round(v, 5).tolist() for f, v in h["tips"].items()}
    out["notes"] = [[*n, h, f] for n, h, f in zip(notes, hands, finger_of)]  # [on, release, midi, velocity, hand or None, finger or None]
    out["unplayable"] = [i for i, h in enumerate(hands) if h is None]
    out["pedal"] = data["pedal"]
    return out


def keys_for_page(result):
    """What the page needs to press the keys in step with the hands."""
    return {"duration": result["duration"], "pedal": result["pedal"],
            "keys": [[on, off, midi, vel] for on, off, midi, vel, hand, _ in result["notes"] if hand is not None]}


if __name__ == "__main__":
    result = plan()
    OUT.write_text(json.dumps(result, separators=(",", ":")))
    OUT_KEYS.write_text(json.dumps(keys_for_page(result), separators=(",", ":")))
    played = sum(h is not None for *_, h, _f in result["notes"])
    print(f"{played}/{len(result['notes'])} notes fingered ({len(result['unplayable'])} unplayable), "
          f"{result['frames']} frames at {FPS} Hz -> {OUT.relative_to(ROOT)}")
