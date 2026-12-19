"""Checks on the shared avatar and its clips. Build first:  ./build.sh"""
import json
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import (VRM_REQUIRED, channel_keys, duration, joint_positions, load, loop_closed,
                        nodes_by_name)

TYPING_BONES = ["leftLowerArm", "rightLowerArm", "leftHand", "rightHand", "head", "chest"]
ENDS = ["leftHand", "rightHand", "leftFoot", "rightFoot"]  # node origins = wrists and ankles
ASCENT_KEYS = 377  # 376 frames + the final one
# Moves 4-13 of the ascent move exactly one limb at a time (frames 60-252 of the schedule
# in blender/scene_boulder.py); update this if the schedule changes.
ONE_LIMB_AT_A_TIME = range(60, 252)
FINGERS = {"IndexProximal": "Hand", "IndexIntermediate": "IndexProximal",  # bone: parent (VRM 1.0 names)
           "ThumbMetacarpal": "Hand", "ThumbProximal": "ThumbMetacarpal"}


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def ascent(avatar):
    return [joint_positions(avatar, "ascent", k) for k in range(ASCENT_KEYS)]


def test_vrm_humanoid_bones_present(avatar):
    assert [b for b in VRM_REQUIRED if b not in nodes_by_name(avatar)] == []


def test_body_parts_follow_their_bones(avatar):
    names = nodes_by_name(avatar)
    children = lambda bone: {avatar.nodes[c].name for c in avatar.nodes[names[bone]].children or []}
    assert "HandL" in children("leftHand") and "HandR" in children("rightHand")
    assert {"Head", "Hair", "EyeL", "EyeR", "Headset"} <= children("head")
    assert {"FingersRA"} <= children("rightIndexProximal") and {"ThumbLB"} <= children("leftThumbProximal")


def test_finger_bones_hang_off_the_hands(avatar):
    names = nodes_by_name(avatar)
    for side in ("left", "right"):
        for bone, parent in FINGERS.items():
            assert names[side + bone] in avatar.nodes[names[side + parent]].children, side + bone


@pytest.mark.parametrize("clip", ["typing", "ascent", "run", "reading"])
def test_other_clips_keep_the_fingers_straight(avatar, clip):
    """Without a grip the fingers follow the hand: every finger key is the bone's rest rotation."""
    names = nodes_by_name(avatar)
    for side in ("left", "right"):
        for bone in FINGERS:
            rest = np.array(avatar.nodes[names[side + bone]].rotation or [0, 0, 0, 1])
            q = channel_keys(avatar, clip, side + bone)
            assert np.minimum(np.abs(q - rest).max(1), np.abs(q + rest).max(1)).max() < 1e-6, (clip, side + bone)


def test_rest_pose_is_standing_y_up(avatar):
    """Rest hips at ankle height (0.07) + leg length, on glTF's +Y."""
    hips = avatar.nodes[nodes_by_name(avatar)["hips"]]
    np.testing.assert_allclose(hips.translation, [0, 0.07 + 0.4305 + 0.4005, 0], atol=1e-6)


def test_clips_and_durations(avatar):
    assert sorted(a.name for a in avatar.animations) == ["ascent", "reading", "run", "teleop", "typing"]
    assert duration(avatar, "typing") == pytest.approx(2.0)
    assert duration(avatar, "ascent") == pytest.approx((ASCENT_KEYS - 1) / 24)
    assert duration(avatar, "run") == pytest.approx(0.75)
    demo = json.loads((Path(__file__).resolve().parent.parent / "web" / "assets" / "teleop_demo.json").read_text())
    assert duration(avatar, "teleop") == pytest.approx((demo["frames"] - 1) / demo["fps"], abs=1 / 24)


def test_typing_moves_and_loops(avatar):
    for bone in TYPING_BONES:
        q = channel_keys(avatar, "typing", bone)
        assert len(q) == 49, bone  # 48-frame loop + closing frame
        assert np.ptp(q, axis=0).max() > 1e-3, f"{bone} does not move"
        assert loop_closed(q), bone


def test_typing_wrists_never_below_keyboard_rest(avatar):
    """Wrist targets only ever lift from 0.80 m, so FK must never put them lower."""
    for k in range(49):
        p = joint_positions(avatar, "typing", k)
        for side in ("leftHand", "rightHand"):
            assert p[side][1] >= 0.80 - 1e-5, (k, side, p[side])


def test_ascent_starts_standing_on_the_pad(ascent):
    """Toes 4 cm above the 0.10 m pad, ankles 3 cm above the toes."""
    for foot in ("leftFoot", "rightFoot"):
        assert ascent[0][foot][1] == pytest.approx(0.10 + 0.04 + 0.03, abs=1e-3)


def test_ascent_ends_standing_on_top(ascent):
    end = ascent[-1]
    ankles = (end["leftFoot"][1] + end["rightFoot"][1]) / 2
    assert ankles > 2.7                                   # up on the boulder (top ~2.75 m)
    assert end["hips"][1] - ankles == pytest.approx(0.81, abs=2e-3)  # standing, legs not locked
    assert end["hips"][1] - ascent[0]["hips"][1] > 2.5


def test_ascent_has_no_pops(ascent):
    """Largest joint move between consecutive frames; an IK flip shows up as ~0.3 m."""
    jump = max(np.linalg.norm(b[n] - a[n]) for a, b in zip(ascent, ascent[1:]) for n in a)
    assert jump < 0.12


def test_ascent_always_holding_on(ascent):
    """Something always stays planted, and while climbing, three limbs hold still while one moves."""
    for k, (a, b) in enumerate(zip(ascent, ascent[1:])):
        still = sum(np.linalg.norm(b[e] - a[e]) < 1e-4 for e in ENDS)
        assert still >= (3 if k in ONE_LIMB_AT_A_TIME else 1), (k, still)


def test_run_loops(avatar):
    for bone in ["leftUpperLeg", "rightUpperLeg", "leftLowerArm", "hips"]:
        q = channel_keys(avatar, "run", bone)
        assert len(q) == 19, bone  # 18-frame cycle + closing frame
        assert loop_closed(q), bone


def test_run_planted_foot_sweeps_back_at_running_speed(avatar):
    """While a foot is on the ground it slides back under the hips at exactly CYCLE_DIST / 0.75 s,
    so when the page moves the body forward at the same rate the foot stays put in the world."""
    keys = [joint_positions(avatar, "run", k) for k in range(19)]
    dt, speed = 0.75 / 18, 1.95 / 0.75
    for foot, first_stance_key in (("rightFoot", 0), ("leftFoot", 9)):  # right lands at t=0, left at t=0.5
        for k in range(first_stance_key, first_stance_key + 4):  # stance is 27% of 18 frames: 4 intervals
            backward = keys[k + 1][foot][2] - keys[k][foot][2]  # the avatar faces glTF -Z, so backward is +Z
            assert backward / dt == pytest.approx(speed, abs=1e-3), (foot, k)
            assert keys[k][foot][1] == pytest.approx(0.07, abs=1e-4)  # ankle at standing height: foot on the ground


@pytest.mark.parametrize("scene", ["desk", "boulder"])
def test_scene_files_are_props_only(scene):
    g = load(scene)
    assert "hips" not in nodes_by_name(g)
    assert not g.animations
