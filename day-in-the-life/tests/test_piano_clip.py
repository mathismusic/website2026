"""The avatar's 'piano' clip (blender/avatar_piano.py through blender/hand_ik.py, from blender/piano_hands.json): forward
kinematics of avatar.glb, posed in the piano's frame (the page parents the avatar to the piano's group), against the
hand plan and the piano's keys. Build first:  python tools/piano_hands.py  then  ./build.sh (build_avatar)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import AVATAR, clip_matrices, duration, fingertips, load, source_constants, world_matrices

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import piano_hands as ph  # noqa: E402

PLAN = json.loads((ROOT / "blender" / "piano_hands.json").read_text())
FPS = 24                                  # the avatar's clip rate (every clip in avatar.glb)
FRAMES = round(PLAN["duration"] * FPS)
DIGITS = {"1": "Thumb", "2": "Index", "3": "Middle", "4": "Ring", "5": "Little"}
CLIP = source_constants("avatar_piano.py")
HIPS = np.array([0, 0.50 + AVATAR["SEAT_DEPTH"], 0.48])  # the 'seat' node (0, 0.50, 0.48) + SEAT_DEPTH, glTF


def plan_index(k):
    """The plan sample clip key k is posed from: the first at or after it (blender/avatar_piano.plan_sample)."""
    return min(math.ceil(k * PLAN["fps"] / FPS - 1e-9), PLAN["frames"] - 1)


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def keys_fk(avatar):
    return clip_matrices(avatar, "piano")


@pytest.fixture(scope="module")
def keys():
    return ph.read_keys()


def tips_at(m, hand):
    return fingertips(m, "left" if hand == "L" else "right")


def onset_misses(keys_fk, keys, plan, shift=0.0):
    """Fingered notes whose assigned fingertip isn't on its key's contact point (5 mm; a white key's anywhere from there
    to WHITE_IN further in; down no further than the key's dip) at the first clip key in the note's press, the keys
    moved `shift` along the keyboard."""
    bad = []
    for on, off, midi, _, hand, f in plan["notes"]:
        if hand is None:
            continue
        k = math.ceil(on * FPS - 1e-9)
        if k / FPS > off:
            continue  # a press shorter than a clip frame
        tip = tips_at(keys_fk[k], hand)[DIGITS[str(f)]]
        x, top, z = keys[midi]["contact"][0] + shift, keys[midi]["top"], keys[midi]["contact"][2]
        z_in = z - (0 if keys[midi]["black"] else ph.WHITE_IN)  # a white key may be struck further in (beside a black)
        if abs(tip[0] - x) > 0.005 or not z_in - 0.005 <= tip[2] <= z + 0.005 or not top - ph.PRESS - 0.005 <= tip[1] <= top + 0.005:
            bad.append((on, midi, hand, f))
    return bad


def test_a_lap_long(avatar):
    assert duration(avatar, "piano") == pytest.approx(38.8, abs=1 / FPS)


def test_every_fingered_note_starts_under_its_finger(keys_fk, keys):
    assert onset_misses(keys_fk, keys, PLAN) == []
    assert sum(h is not None for *_, h, f in PLAN["notes"]) >= 0.93 * len(PLAN["notes"])


def test_the_onset_check_catches_a_hand_a_key_off(keys_fk, keys):
    """Test of the test above: the same plan shifted one white key along the keyboard misses (nearly) every note."""
    assert len(onset_misses(keys_fk, keys, PLAN, shift=ph.WHITE)) > 0.9 * sum(h is not None for *_, h, f in PLAN["notes"])


def test_pressing_fingertips_stay_on_their_targets_through_every_press(keys_fk):
    worst = 0.0
    for k, m in enumerate(keys_fk):
        j = plan_index(k)
        for hand in "LR":
            tips = tips_at(m, hand)
            for f, d in DIGITS.items():
                target = PLAN["hands"][hand]["tips"][f][j]
                if target[3]:
                    worst = max(worst, np.linalg.norm(tips[d] - target[:3]))
    assert worst < 0.005


def key_top_under(keys, p):
    """The key top under a point (glTF): a black key's over its footprint, a white key's over the keyboard."""
    for k in keys.values():
        if k["black"] and abs(p[0] - k["x"]) < 0.0065 and p[2] < k["front"] + 0.002 and p[2] > k["front"] - k["length"]:
            return k["top"]
    return max(k["top"] for k in keys.values() if not k["black"])


def test_idle_fingertips_stay_above_the_keys(keys_fk, keys):
    """No finger that isn't pressing sinks into a key (3 mm clear of the key top under it)."""
    front = max(k["front"] for k in keys.values() if not k["black"])
    worst = 1.0
    for k, m in enumerate(keys_fk):
        j = plan_index(k)
        for hand in "LR":
            for f, d in DIGITS.items():
                p = tips_at(m, hand)[d]
                if not PLAN["hands"][hand]["tips"][f][j][3] and p[2] <= front:  # over the keys
                    worst = min(worst, p[1] - key_top_under(keys, p))
    assert worst >= 0.003


def test_wrists_follow_the_plan(keys_fk):
    worst = max(np.linalg.norm(m[side + "Hand"][:3, 3] - PLAN["hands"][hand]["wrist"][plan_index(k)])
                for k, m in enumerate(keys_fk) for hand, side in (("L", "left"), ("R", "right")))
    assert worst < 0.01


def test_seated_on_the_stool(keys_fk):
    for m in keys_fk:
        np.testing.assert_allclose(m["hips"][:3, 3], HIPS, atol=1e-5)


def test_left_foot_flat_on_the_floor(keys_fk):
    for m in keys_fk:
        assert m["leftFoot"][1, 3] == pytest.approx(AVATAR["ANKLE"], abs=1e-4)
        assert (m["leftFoot"] @ [0, AVATAR["FOOT"], 0, 1])[1] == pytest.approx(AVATAR["TOE_HEIGHT"], abs=1e-4)


@pytest.fixture(scope="module")
def rest(avatar):
    return world_matrices(avatar)


def shoe_point(m, rest, along):
    """A point on the right shoe's sole `along` m in front of the ankle in the rest pose (the sole is level then, ANKLE
    under the ankle), carried with the foot to its pose in m (glTF: y up, the player looks along -z)."""
    turn = m["rightFoot"][:3, :3] @ np.linalg.inv(rest["rightFoot"][:3, :3])
    return m["rightFoot"][:3, 3] + turn @ np.array([0, -AVATAR["ANKLE"], -along])


def test_right_foot_works_the_sustain_pedal(keys_fk, rest):
    """The shoe's ball rests on the pedal PEDAL_LEVER in front of its hinge, down PEDAL_DIP through each pedal span
    (with its ramps), and the heel stays on the floor."""
    hinge = np.array([0.06, 0.097, -0.265])  # pedal_sustain, glTF
    pressed = released = 0
    for k, m in enumerate(keys_fk):
        t = k / FPS
        press = max([min(max((t - a) / CLIP["PEDAL_RAMP"], 0), 1) * min(max((b - t) / CLIP["PEDAL_RAMP"] + 1, 0), 1)
                     for a, b in PLAN["pedal"]], default=0.0)
        ball, heel = shoe_point(m, rest, CLIP["BALL"]), shoe_point(m, rest, CLIP["HEEL"])
        want = hinge + [0, -CLIP["PEDAL_DIP"] * press, CLIP["PEDAL_LEVER"]]  # the player is at +z
        assert np.linalg.norm(ball - want) < 0.005, (t, ball, want)
        assert abs(heel[1]) < 0.005, (t, heel)
        pressed += press == 1
        released += press == 0
    assert pressed > 100 and released > 100


def test_the_hands_never_touch(keys_fk):
    """Every joint and fingertip of one hand stays 2 cm clear of every one of the other's."""
    names = ["Hand"] + [d + s for d in ("Index", "Middle", "Ring", "Little") for s in ("Proximal", "Intermediate", "Distal")] \
        + ["Thumb" + s for s in ("Metacarpal", "Proximal", "Distal")]
    worst = 1.0
    for m in keys_fk:
        pts = {side: np.array([m[side + n][:3, 3] for n in names] + list(fingertips(m, side).values())) for side in ("left", "right")}
        worst = min(worst, np.linalg.norm(pts["left"][:, None] - pts["right"][None], axis=2).min())
    assert worst > 0.02
