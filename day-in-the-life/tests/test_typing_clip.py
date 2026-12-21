"""The avatar's 'typing' clip (blender/avatar_typing.py through blender/hand_ik.py, from blender/typing_hands.json):
forward kinematics of avatar.glb, posed in the desk scene's frame, against the typing plan and the keyboard in desk.glb.
Build first:  python tools/typing_hands.py  then  ./build.sh (build_avatar)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import AVATAR, clip_matrices, duration, fingertips, load, source_constants

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import typing_hands as th  # noqa: E402

PLAN = json.loads((ROOT / "blender" / "typing_hands.json").read_text())
FPS = 24
DIGITS = {"1": "Thumb", "2": "Index", "3": "Middle", "4": "Ring", "5": "Little"}
DESK = source_constants("scene_desk.py")
HIPS = np.array([0, DESK["SEAT_TOP"] + AVATAR["SEAT_DEPTH"], 0])


def plan_index(k):
    """The plan sample clip key k is posed from: the first at or after it (blender/avatar_piano.plan_sample)."""
    return min(math.ceil(k * PLAN["fps"] / FPS - 1e-9), PLAN["frames"] - 1)


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def keys_fk(avatar):
    return clip_matrices(avatar, "typing")


@pytest.fixture(scope="module")
def keys():
    return th.read_keys()


def side(hand):
    return "left" if hand == "L" else "right"


def press_misses(keys_fk, keys, shift=0.0):
    """Key presses whose finger isn't on its key (5 mm from the key top pushed down its travel) at the first clip key
    in the press, the keys moved `shift` along the rows."""
    bad = []
    for code, down, up, hand, f in PLAN["presses"]:
        k = math.ceil(down * FPS - 1e-9)
        if k / FPS >= up:
            continue  # a press shorter than a clip frame
        tip = fingertips(keys_fk[k], side(hand))[DIGITS[str(f)]]
        spot = [th.SPACE_SPOT if hand == "R" else -th.SPACE_SPOT, 0, 0] if code == "Space" else 0
        if np.linalg.norm(tip - (keys[code] + spot + [shift, -th.PRESS, 0])) > 0.005:
            bad.append((code, down))
    return bad


def test_a_lap_long(avatar):
    assert duration(avatar, "typing") == pytest.approx(38.8, abs=1 / FPS)


def test_every_keystroke_is_under_its_finger(keys_fk, keys):
    assert press_misses(keys_fk, keys) == []


def test_the_press_check_catches_a_keyboard_a_key_off(keys_fk, keys):
    """Test of the test above: the keys moved one key along the rows and (nearly) every press misses."""
    timed = sum(math.ceil(d * FPS - 1e-9) / FPS < u for _, d, u, *_ in PLAN["presses"])
    assert len(press_misses(keys_fk, keys, shift=th.read_keys()["KeyJ"][0] - th.read_keys()["KeyH"][0])) > 0.9 * timed


def test_pressing_fingertips_stay_on_their_targets_through_every_press(keys_fk):
    worst = 0.0
    for k, m in enumerate(keys_fk):
        j = plan_index(k)
        for hand in "LR":
            tips = fingertips(m, side(hand))
            for f, d in DIGITS.items():
                target = PLAN["hands"][hand]["tips"][f][j]
                if target[3]:
                    worst = max(worst, np.linalg.norm(tips[d] - target[:3]))
    assert worst < 0.005


def test_idle_fingertips_stay_above_the_keys(keys_fk, keys):
    """Fingers not pressing stay 3 mm above the key tops (all level) wherever they are over the keyboard."""
    xs, zs = [p[0] for p in keys.values()], [p[2] for p in keys.values()]
    top = max(p[1] for p in keys.values())
    worst = 1.0
    for k, m in enumerate(keys_fk):
        j = plan_index(k)
        for hand in "LR":
            for f, d in DIGITS.items():
                p = fingertips(m, side(hand))[d]
                over = min(xs) - 0.01 <= p[0] <= max(xs) + 0.01 and min(zs) - 0.01 <= p[2] <= max(zs) + 0.01
                if over and not PLAN["hands"][hand]["tips"][f][j][3]:
                    worst = min(worst, p[1] - top)
    assert worst >= 0.003


def test_wrists_follow_the_plan(keys_fk):
    worst = max(np.linalg.norm(m[side(hand) + "Hand"][:3, 3] - PLAN["hands"][hand]["wrist"][plan_index(k)])
                for k, m in enumerate(keys_fk) for hand in "LR")
    assert worst < 0.01


def test_seated_with_the_feet_on_the_floor(keys_fk):
    for m in keys_fk:
        np.testing.assert_allclose(m["hips"][:3, 3], HIPS, atol=1e-5)
        for foot in ("leftFoot", "rightFoot"):
            assert (m[foot] @ [0, AVATAR["FOOT"], 0, 1])[1] == pytest.approx(AVATAR["TOE_HEIGHT"], abs=1e-4)
