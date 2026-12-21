"""Krishna typing his desk caption into a code editor: every keystroke, which finger presses it, and where the hands
are, for the avatar's 'typing' clip and the page's keyboard and screen.

Input:  web/captions.js (the desk caption: the text he types, as a Python comment block)
        web/assets/desk.glb (the keyboard: a node per key named by its KeyboardEvent.code, under 'keyboard')
Output: web/assets/typing_keys.json, what the page needs: key presses [code, down, up], the typed characters with their
        times (the screen shows the ones typed so far), and the editor's lines;
        blender/typing_hands.json, which the Blender IK solve reads to bake the 'typing' clip: per FPS frame each
        wrist's position and each fingertip's target (a finger pressing a key is on its top, pushed down with it).

    python tools/typing_hands.py        (dayinlife env: numpy)

Touch typing on a US layout: the standard finger for every key, the right thumb on the space bar, and Shift on the
hand that isn't typing the letter. Rhythm: a key on the other hand comes quicker than one on the same hand, the same
finger moving to a new key is slowest, and words, punctuation and new lines add pauses; seeded jitter on top, scaled
so the typing averages WPM.
"""
import json
import re
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAPTIONS = ROOT / "web" / "captions.js"
DESK = ROOT / "web" / "assets" / "desk.glb"
OUT = ROOT / "blender" / "typing_hands.json"
OUT_KEYS = ROOT / "web" / "assets" / "typing_keys.json"

FPS = 60
DURATION = 38.8      # s: the clip is one ride lap; it types, then rests with the hands on the home row
WPM = 90             # words (5 characters) per minute, excluding the pauses below
WIDTH = 58           # characters per comment line before wrapping
PRESS = 0.003        # m: key travel
HOLD = 0.085         # s: a key is held down this long
LIFT = 0.008         # m: resting fingertips hover this far above their home keys
APPROACH = 0.07      # s: a finger moves from rest to over its key this long before pressing, and back after
SHIFT_LEAD, SHIFT_LAG = 0.06, 0.03   # s: Shift goes down before the key and comes up after it
SPACE_SPOT = 0.03    # m: each thumb rests on (and presses) the space bar this far either side of its centre
# The same hand as at the piano (tools/piano_hands.py, measured with blender/hand_ik.py): the wrist WRIST_BACK behind
# (towards the typist) and WRIST_UP above the key tops under the resting fingers, and how far each fingertip reaches
# from it, sideways (m, + towards the little finger) and forward (towards the keyboard's far rows). A finger reaching a
# key outside its range takes the wrist with it, just far enough.
from piano_hands import FORWARD, SPREAD, WRIST_BACK, WRIST_UP  # noqa: E402
JITTER = 0.15        # +-fraction of random variation per interval
SEED = 3

HOME = {"L": ["KeyA", "KeyS", "KeyD", "KeyF"], "R": ["KeyJ", "KeyK", "KeyL", "Semicolon"]}  # little ... index for L
# finger 1 = thumb, 2 = index, 3 = middle, 4 = ring, 5 = little
FINGER = {}
for hand, rows in {
    "L": {5: "Backquote Digit1 Tab KeyQ CapsLock KeyA ShiftLeft KeyZ", 4: "Digit2 KeyW KeyS KeyX", 3: "Digit3 KeyE KeyD KeyC",
          2: "Digit4 Digit5 KeyR KeyT KeyF KeyG KeyV KeyB"},
    "R": {2: "Digit6 Digit7 KeyY KeyU KeyH KeyJ KeyN KeyM", 3: "Digit8 KeyI KeyK Comma", 4: "Digit9 KeyO KeyL Period",
          5: "Digit0 Minus Equal KeyP BracketLeft BracketRight Backslash Semicolon Quote Enter ShiftRight Slash Backspace",
          1: "Space"},
}.items():
    for f, codes in rows.items():
        for code in codes.split():
            FINGER[code] = (hand, f)
SHIFTED = {":": "Semicolon", '"': "Quote", "?": "Slash", "!": "Digit1", "#": "Digit3", "(": "Digit9", ")": "Digit0"}
PLAIN = {" ": "Space", ",": "Comma", ".": "Period", "'": "Quote", ";": "Semicolon", "/": "Slash", "-": "Minus", "\n": "Enter"}


def caption_text(path=CAPTIONS):
    m = re.search(r"desk:\s*\{.*?text:\s*([\"'])(.*?)(?<!\\)\1", path.read_text(), re.S)
    return m.group(2).replace("\\'", "'").replace('\\"', '"')


def comment_lines(text, width=WIDTH):
    """The caption as a Python comment block, wrapped at word boundaries."""
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    return [f"# {ln}" for ln in lines + [line]]


def key_for(ch):
    """(code, shifted) for a character."""
    if ch.isalpha():
        return f"Key{ch.upper()}", ch.isupper()
    if ch.isdigit():
        return f"Digit{ch}", False
    if ch in SHIFTED:
        return SHIFTED[ch], True
    return PLAIN[ch], False


def read_keys(path=DESK):
    """Top-centre position of every key (desk glTF frame, Y-up), from the 'keyboard' node's children."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + n])
    nodes = gltf["nodes"]

    def matrix(nd):
        m = np.eye(4)
        if "matrix" in nd:
            return np.array(nd["matrix"]).reshape(4, 4).T
        x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m[:3, :3] = r * np.array(nd.get("scale", [1, 1, 1]))
        m[:3, 3] = nd.get("translation", [0, 0, 0])
        return m

    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}

    def world(i):
        return world(parent[i]) @ matrix(nodes[i]) if i in parent else matrix(nodes[i])

    board = next(i for i, nd in enumerate(nodes) if nd.get("name") == "keyboard")
    return {nodes[c]["name"]: world(c)[:3, 3] for c in nodes[board].get("children", [])}


def reach_shift(key, wrist, hand, f, toward_typist):
    """How far the wrist must move from `wrist` for finger f to reach `key` within its SPREAD and FORWARD ranges."""
    sign = 1 if hand == "R" else -1
    side = (key[0] - wrist[0]) * sign
    ahead = ((wrist[2] - toward_typist * WRIST_BACK) - key[2]) * toward_typist  # past the resting fingers' row
    lo, hi = SPREAD[f]
    flo, fhi = FORWARD[f]
    return np.array([sign * (side - np.clip(side, lo, hi)), 0.0, -toward_typist * (ahead - np.clip(ahead, flo, fhi))])


def keystrokes(lines, rng):
    """[(time, code, shifted, char)] for typing the lines (each new line after an Enter). The rhythm's intervals are
    scaled so the whole text, pauses included, takes exactly as long as WPM says."""
    chars = "\n".join(lines)
    intervals, prev = [], None
    for ch in chars:
        code, shifted = key_for(ch)
        hand, finger = FINGER[code]
        if prev is not None:
            ph, pf, pcode, pch = prev
            k = 0.8 if ph != hand else 1.4 if pf == finger and pcode != code else 1.0
            if pch == " ":
                k *= 1.15                    # starting a word
            if pch in ",.:;" or ch in ",.:;":
                k *= 1.6                     # around punctuation
            if pch == "\n":
                k *= 2.5                     # finding the start of the new line
            if shifted:
                k *= 1.2
            intervals.append(k * (1 + JITTER * (2 * rng.random() - 1)))
        prev = (hand, finger, code, ch)
    intervals = np.array(intervals) * (len(chars) - 1) * 60.0 / (WPM * 5) / sum(intervals)
    times = np.concatenate([[0.0], np.cumsum(intervals)])
    return [[float(t), *key_for(ch), ch] for t, ch in zip(times, chars)]


def plan(captions=CAPTIONS, desk=DESK):
    rng = np.random.default_rng(SEED)
    lines = comment_lines(caption_text(captions))
    strokes = keystrokes(lines, rng)
    keys = read_keys(desk)
    start = 0.6  # s into the clip: the first key
    presses = []  # [code, down, up, hand, finger]
    for t, code, shifted, _ in strokes:
        t = round(t + start, 3)  # times are rounded once, here, so the hands and the files agree to the frame
        hand, finger = FINGER[code]
        if shifted:
            shift = "ShiftLeft" if hand == "R" else "ShiftRight"
            presses.append([shift, round(t - SHIFT_LEAD, 3), round(t + HOLD + SHIFT_LAG, 3), *FINGER[shift]])
        presses.append([code, t, round(t + HOLD, 3), hand, finger])
    t = np.arange(int(round(DURATION * FPS)) + 1) / FPS
    rest = {}
    for hand, codes in HOME.items():
        fingers = [5, 4, 3, 2] if hand == "L" else [2, 3, 4, 5]
        for code, f in zip(codes, fingers):
            rest[(hand, f)] = keys[code] + [0, LIFT, 0]
        rest[(hand, 1)] = keys["Space"] + [(-SPACE_SPOT if hand == "L" else SPACE_SPOT), LIFT, 0]
    home_row_y = np.mean([keys[c][1] for c in HOME["L"] + HOME["R"]])
    toward_typist = np.sign(keys["Space"][2] - keys["KeyF"][2]) or 1.0  # the space bar is nearer the typist
    out = {"fps": FPS, "frames": len(t), "duration": DURATION, "hands": {}}
    for hand in ("L", "R"):
        middle = keys[HOME[hand][2] if hand == "L" else HOME[hand][1]]  # the wrist rests behind the middle finger's key
        rest_wrist = middle + [0, WRIST_UP, toward_typist * WRIST_BACK]
        wrist = np.tile(rest_wrist, (len(t), 1))
        tips = {}
        for f in range(1, 6):
            tip = np.tile(rest[(hand, f)], (len(t), 1))
            pressed = np.zeros(len(t), bool)
            for code, down, up, h, ff in presses:
                if h != hand or ff != f:
                    continue
                top = keys[code] + ([SPACE_SPOT if hand == "R" else -SPACE_SPOT, 0, 0] if code == "Space" else 0)
                near = (t >= down - APPROACH) & (t < up + APPROACH)
                s = np.clip(np.minimum(t[near] - (down - APPROACH), (up + APPROACH) - t[near]) / APPROACH, 0, 1)[:, None]
                hover = top + [0, LIFT, 0]
                tip[near] = tip[near] * (1 - s) + hover * s  # over the key
                down_span = (t >= down) & (t < up)
                tip[down_span] = top - [0, PRESS, 0]  # pressed to the bottom of its travel
                pressed[down_span] = True
                wrist[near] += reach_shift(top, rest_wrist, hand, f, toward_typist) * s
            tips[str(f)] = np.round(np.column_stack([tip, pressed]), 5).tolist()
        out["hands"][hand] = {"wrist": np.round(wrist, 5).tolist(), "tips": tips}
    out["presses"] = [[c, round(d, 3), round(u, 3), h, f] for c, d, u, h, f in presses]
    out["typed"] = [[round(t0 + start, 3), ch] for t0, _, _, ch in strokes]  # the same rounding as the presses
    out["lines"] = lines
    out["home_row_y"] = float(home_row_y)
    return out


def keys_for_page(result):
    return {"duration": result["duration"], "lines": result["lines"],
            "presses": [[c, d, u] for c, d, u, *_ in result["presses"]], "typed": result["typed"]}


if __name__ == "__main__":
    result = plan()
    OUT.write_text(json.dumps(result, separators=(",", ":")))
    OUT_KEYS.write_text(json.dumps(keys_for_page(result), separators=(",", ":")))
    first, last = result["typed"][0][0], result["typed"][-1][0]
    n = len(result["typed"])
    print(f"{n} characters in {last - first:.1f} s ({(n - 1) / 5 / ((last - first) / 60):.1f} wpm incl. pauses), {len(result['lines'])} lines, "
          f"{len(result['presses'])} key presses -> {OUT.relative_to(ROOT)}, {OUT_KEYS.relative_to(ROOT)}")
