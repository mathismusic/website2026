"""tools/typing_hands.py: Krishna typing his desk caption, keystroke by keystroke, before the IK solve.
Build first:  python tools/typing_hands.py   (needs web/assets/desk.glb with its keyboard)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import typing_hands as th  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return th.plan()


@pytest.fixture(scope="module")
def keys():
    return th.read_keys()


def test_it_types_the_desk_caption_as_a_comment(result):
    text = th.caption_text()
    assert " ".join(ln[2:] for ln in result["lines"]) == text
    assert all(ln.startswith("# ") and len(ln) <= th.WIDTH + 2 for ln in result["lines"])
    assert "".join(ch for _, ch in result["typed"]) == "\n".join(result["lines"])


def test_every_keystroke_has_its_key_and_touch_typing_finger(result, keys):
    for code, down, up, hand, finger in result["presses"]:
        assert code in keys
        assert th.FINGER[code] == (hand, finger)
        assert up > down
    for code, hand, finger in [("KeyW", "L", 4), ("KeyB", "L", 2), ("KeyN", "R", 2), ("Comma", "R", 3), ("Space", "R", 1), ("Enter", "R", 5)]:
        assert th.FINGER[code] == (hand, finger)


def test_shift_is_on_the_other_hand(result):
    presses = result["presses"]
    for i, (code, down, up, hand, _) in enumerate(presses):
        if code.startswith("Shift"):
            nxt = presses[i + 1]
            assert nxt[3] != hand and down < nxt[1] and up > nxt[2]  # held across the key it shifts


def test_ninety_words_a_minute(result):
    t = [t for t, _ in result["typed"]]
    assert np.all(np.diff(t) > 0)
    assert (len(t) - 1) / 5 / ((t[-1] - t[0]) / 60) == pytest.approx(th.WPM, abs=0.1)


def test_the_pressing_finger_is_on_its_key(result, keys):
    fps = result["fps"]
    for code, down, up, hand, f in result["presses"]:
        j = int(np.ceil(down * fps - 1e-9))
        if j / fps >= up:
            continue  # a press shorter than a frame
        tip = result["hands"][hand]["tips"][str(f)][j]
        assert tip[3] == 1
        spot = [th.SPACE_SPOT if hand == "R" else -th.SPACE_SPOT, 0, 0] if code == "Space" else 0  # the thumb's place on the bar
        assert np.allclose(tip[:3], keys[code] + spot - [0, th.PRESS, 0], atol=1e-5), (code, tip, keys[code])


def test_the_keyboard_layout_matters(result, monkeypatch):
    """Test of the test above: with every key one key-width off, the fingertips miss their keys."""
    shifted = {c: p + [0.01905, 0, 0] for c, p in th.read_keys().items()}
    monkeypatch.setattr(th, "read_keys", lambda path=th.DESK: shifted)
    real = {c: p for c, p in shifted.items()}
    moved = th.plan()
    monkeypatch.undo()
    keys = th.read_keys()
    code, down, _, hand, f = moved["presses"][0]
    tip = moved["hands"][hand]["tips"][str(f)][int(np.ceil(down * moved["fps"]))]
    assert not np.allclose(tip[:3], keys[code] - [0, th.PRESS, 0], atol=1e-3) and np.allclose(tip[:3], real[code] - [0, th.PRESS, 0], atol=1e-5)


def test_a_pressing_finger_stays_within_its_sideways_reach(result):
    for hand in "LR":
        wrist = np.array(result["hands"][hand]["wrist"])
        for f in range(1, 6):
            tip = np.array(result["hands"][hand]["tips"][str(f)])
            side, pressed = (tip[:, 0] - wrist[:, 0]) * (1 if hand == "R" else -1), tip[:, 3] == 1
            lo, hi = th.SPREAD[f]
            assert (side[pressed] >= lo - 0.005).all() and (side[pressed] <= hi + 0.005).all(), (hand, f)


def reach_offsets(result, hand, f):
    """Per frame: the fingertip's sideways offset from the wrist (+ towards the little finger), how far it is ahead of
    the resting fingers' row (towards the far rows), and pressed."""
    wrist = np.array(result["hands"][hand]["wrist"])
    tip = np.array(result["hands"][hand]["tips"][str(f)])
    side = (tip[:, 0] - wrist[:, 0]) * (1 if hand == "R" else -1)
    return side, (wrist[:, 2] - th.WRIST_BACK) - tip[:, 2], tip[:, 3] == 1


def worst_reach(result):
    worst = 0.0
    for hand in "LR":
        for f in range(1, 6):
            side, ahead, pressed = reach_offsets(result, hand, f)
            for v, (lo, hi) in ((side, th.SPREAD[f]), (ahead, th.FORWARD[f])):
                worst = max(worst, np.maximum(lo - v[pressed], v[pressed] - hi).max(initial=0.0))
    return worst


def test_a_pressing_finger_stays_within_its_forward_reach(result):
    for hand in "LR":
        for f in range(1, 6):
            _, ahead, pressed = reach_offsets(result, hand, f)
            lo, hi = th.FORWARD[f]
            assert (ahead[pressed] >= lo - 0.005).all() and (ahead[pressed] <= hi + 0.005).all(), (hand, f)


def test_without_the_wrist_following_a_reach_some_keys_are_out_of_range(monkeypatch):
    """Test of the two tests above: with the wrist held at rest, the little finger's far keys (Enter) are out of reach."""
    assert worst_reach(th.plan()) <= 0.005
    monkeypatch.setattr(th, "reach_shift", lambda *a: np.zeros(3))
    assert worst_reach(th.plan()) > 0.005


def test_one_key_per_finger_and_hands_apart(result):
    spans = result["presses"]
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if a[1] < b[2] and b[1] < a[2]:
                assert (a[3], a[4]) != (b[3], b[4]), (a, b)  # a finger can't hold two keys
                assert a[0] != b[0], (a, b)                 # nor can two fingers press one key
    left, right = np.array(result["hands"]["L"]["wrist"]), np.array(result["hands"]["R"]["wrist"])
    assert (right[:, 0] - left[:, 0]).min() > 0.08
    for w in (left, right):
        assert (np.linalg.norm(np.diff(w, axis=0), axis=1) * result["fps"]).max() < 1.0


def test_the_page_gets_the_same_presses_and_text():
    page = json.loads((ROOT / "web" / "assets" / "typing_keys.json").read_text())
    planned = json.loads((ROOT / "blender" / "typing_hands.json").read_text())
    assert page["presses"] == [p[:3] for p in planned["presses"]]
    assert page["typed"] == planned["typed"] and page["lines"] == planned["lines"]
