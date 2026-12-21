"""tools/piano_hands.py: which finger plays each note, and where the wrists go, before the IK solve.
Build first:  python tools/export_piano_notes.py  and  python tools/piano_hands.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import piano_hands as ph  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return ph.plan()


@pytest.fixture(scope="module")
def keys():
    return ph.read_keys()


def strikes(result, hand):
    notes = [n if n[4] == hand else None for n in result["notes"]]
    return [(t, [result["notes"][i] for i in idx]) for t, idx in ph.events(notes)]


def test_nearly_every_note_is_fingered(result):
    """Unplayable: notes beyond any one hand (two-octave doublings), a key transcribed twice in one chord, and inner
    black keys of octave-wide chords (the avatar's hand can't spread an octave and reach in that far): 7 of 102."""
    notes = result["notes"]
    assert all(f in range(1, 6) for *_, h, f in notes if h is not None)
    assert len(result["unplayable"]) <= 0.07 * len(notes)


def test_chords_use_distinct_fingers_in_pitch_order_within_reach(result, keys):
    for hand in "LR":
        for _, chord in strikes(result, hand):
            by_pitch = sorted(chord, key=lambda n: n[2])
            fingers = [n[5] for n in by_pitch]
            assert len(set(fingers)) == len(fingers)
            assert fingers == sorted(fingers, reverse=(hand == "L"))  # right hand: higher note, higher finger
            xs = [keys[n[2]]["x"] for n in chord]
            assert max(xs) - min(xs) <= ph.REACH


def test_the_playing_finger_is_on_its_key_at_every_onset(result, keys):
    fps = result["fps"]
    for on, off, midi, _, hand, f in result["notes"]:
        if hand is None:
            continue
        tip = result["hands"][hand]["tips"][str(f)][int(np.ceil(on * fps - 1e-9))]
        k = keys[midi]
        assert tip[3] == 1  # pressed
        assert tip[0] == pytest.approx(k["contact"][0], abs=1e-5)
        assert tip[2] in (pytest.approx(k["contact"][2], abs=1e-5), pytest.approx(k["contact"][2] - ph.WHITE_IN, abs=1e-5))
        assert k["top"] - ph.PRESS <= tip[1] <= k["top"] + 1e-5  # on the key top, at most a full dip down


def side_offsets(result, hand, f):
    """Per frame: the fingertip's sideways offset from its wrist (positive towards the little finger), and pressed."""
    wrist = np.array(result["hands"][hand]["wrist"])
    tip = np.array(result["hands"][hand]["tips"][str(f)])
    return (tip[:, 0] - wrist[:, 0]) * (1 if hand == "R" else -1), tip[:, 3] == 1


def test_a_pressing_finger_stays_within_its_sideways_reach(result):
    """The IK can only spread a finger so far from the wrist: every pressed frame is within that finger's range."""
    for hand in "LR":
        for f in range(1, 6):
            side, pressed = side_offsets(result, hand, f)
            lo, hi = ph.SPREAD[f]
            assert (side[pressed] >= lo - 0.005).all() and (side[pressed] <= hi + 0.005).all(), (hand, f)


def forward_offsets(result, hand, f):
    """Per frame: how far ahead (towards the piano) of the chord's contact depth the fingertip is, and pressed."""
    wrist = np.array(result["hands"][hand]["wrist"])
    tip = np.array(result["hands"][hand]["tips"][str(f)])
    return (wrist[:, 2] - ph.WRIST_BACK) - tip[:, 2], tip[:, 3] == 1


def test_a_pressing_finger_stays_within_its_forward_reach(result):
    """The thumb and little finger hardly reach past the wrist's chord depth: every pressed frame is in range."""
    for hand in "LR":
        for f in range(1, 6):
            ahead, pressed = forward_offsets(result, hand, f)
            lo, hi = ph.FORWARD[f]
            assert (ahead[pressed] >= lo - 0.005).all() and (ahead[pressed] <= hi + 0.005).all(), (hand, f)


def test_the_wrist_sits_where_this_hand_plays_naturally(result, keys):
    """At every strike the wrist is WRIST_BACK behind and WRIST_UP above the chord's contact points (their mean), and
    always somewhere between the white and the black keys' positions."""
    fps = result["fps"]
    for hand in "LR":
        w = np.array(result["hands"][hand]["wrist"])
        for on, chord in strikes(result, hand):
            k = int(np.ceil(on * fps - 1e-9))
            contact = np.mean([keys[n[2]]["contact"] for n in chord], axis=0)
            assert w[k, 1] == pytest.approx(np.mean([keys[n[2]]["top"] for n in chord]) + ph.WRIST_UP, abs=1e-5)
            assert w[k, 2] == pytest.approx(contact[2] + ph.WRIST_BACK, abs=1e-5)
        white_top = max(k["top"] for k in keys.values() if not k["black"])
        assert (w[:, 1] >= white_top + ph.WRIST_UP - 1e-6).all() and (w[:, 1] <= white_top + 0.0125 + ph.WRIST_UP + 1e-6).all()


def test_without_letting_go_held_keys_would_overstretch_the_fingers(monkeypatch):
    """Test of the tests above: holding every key to its note's end (no release when the hand moves on, no range in
    the fingering) breaks both the sideways and the forward reach."""
    monkeypatch.setattr(ph, "SPREAD", {f: (-10.0, 10.0) for f in range(1, 6)})
    monkeypatch.setattr(ph, "FORWARD", {f: (-10.0, 10.0) for f in range(1, 6)})
    loose = ph.plan()
    monkeypatch.undo()
    worst_side = worst_ahead = 0.0
    for hand in "LR":
        for f in range(1, 6):
            side, pressed = side_offsets(loose, hand, f)
            lo, hi = ph.SPREAD[f]
            worst_side = max(worst_side, np.maximum(lo - side[pressed], side[pressed] - hi).max(initial=0.0))
            ahead, pressed = forward_offsets(loose, hand, f)
            lo, hi = ph.FORWARD[f]
            worst_ahead = max(worst_ahead, np.maximum(lo - ahead[pressed], ahead[pressed] - hi).max(initial=0.0))
    assert worst_side > 0.02 and worst_ahead > 0.01


def test_hands_never_cross_and_move_smoothly(result):
    left, right = np.array(result["hands"]["L"]["wrist"]), np.array(result["hands"]["R"]["wrist"])
    assert (right[:, 0] - left[:, 0]).min() >= 0.10
    for w in (left, right):
        assert (np.linalg.norm(np.diff(w, axis=0), axis=1) * result["fps"]).max() <= 3.5  # m/s


def test_one_key_per_finger_and_one_finger_per_key_at_a_time(result):
    spans = [(on, off, midi, hand, f) for on, off, midi, _, hand, f in result["notes"] if hand is not None]
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            overlap = a[0] < b[1] and b[0] < a[1]
            if overlap and (a[3], a[4]) == (b[3], b[4]):
                assert a[2] == b[2], (a, b)  # the same finger can't hold two keys
            if overlap:
                assert not (a[2] == b[2] and (a[3], a[4]) != (b[3], b[4])), (a, b)  # nor two fingers one key


def test_the_page_presses_exactly_the_fingered_notes():
    page = json.loads((ROOT / "web" / "assets" / "piano_keys.json").read_text())
    planned = json.loads((ROOT / "blender" / "piano_hands.json").read_text())
    fingered = [n[:4] for n in planned["notes"] if n[4] is not None]
    assert page["keys"] == fingered
    original = json.loads((ROOT / "web" / "assets" / "piano_notes.json").read_text())["notes"]
    for on, off, midi, _ in page["keys"]:  # released no later than the transcription says
        assert any(o[0] == on and o[2] == midi and off <= o[1] + 1e-9 for o in original)
