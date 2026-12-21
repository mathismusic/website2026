"""The teleop clip (blender/scene_teleop.py): the avatar's right wrist replays the recorded gripper motion 1:1,
beside the robot, and the fist closes between the recorded gripper commands. All in glTF Y-up, robot base frame."""
import json
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import AVATAR, channel_keys, joint_positions, load

DEMO = json.loads((Path(__file__).resolve().parent.parent / "web" / "assets" / "teleop_demo.json").read_text())
OFFSET = np.array([0, 0, -1.10])  # 1.1 m to the robot's left (+y Z-up = -z Y-up); must match scene_teleop.py
BENCH = 0.615
REACH = AVATAR["UPPER_ARM"] + AVATAR["LOWER_ARM"]
FLIPS = (np.flatnonzero(np.diff(DEMO["grip_command"])) + 1) / DEMO["fps"]  # close, open


@pytest.fixture(scope="module")
def keys():
    g = load("avatar")
    n = len(channel_keys(g, "teleop", "rightHand"))
    return np.arange(n) / 24, [joint_positions(g, "teleop", k) for k in range(n)]


def test_right_wrist_follows_the_gripper(keys):
    """FK of the clip (the rightHand node origin = wrist) against the recorded panda_hand, interpolated at
    each key's time (clip time = demo time, held at the end) and shifted by OFFSET."""
    times, pos = keys
    hand = np.array(DEMO["poses"]).reshape(DEMO["frames"], len(DEMO["bodies"]), 7)[:, DEMO["bodies"].index("panda_hand"), :3]
    demo_t = np.arange(DEMO["frames"]) / DEMO["fps"]
    for t, p in zip(times, pos):
        expect = [np.interp(min(t, demo_t[-1]), demo_t, hand[:, i]) for i in range(3)] + OFFSET
        assert np.linalg.norm(p["rightHand"] - expect) < 2e-3, t


def curl(p, side):
    return np.linalg.norm(p[side + "IndexIntermediate"] - p[side + "Hand"])


def test_fist_closes_between_the_commands(keys):
    """Fingers straight before the close ramp and after the open ramp; curled (middle knuckle >= 1 cm nearer the
    wrist) once the close ramp is over until the open ramp starts. The left hand never curls."""
    times, pos = keys
    close, open_ = FLIPS
    straight = {side: curl(pos[0], side) for side in ("left", "right")}
    for t, p in zip(times, pos):
        if close + 0.12 <= t <= open_ - 0.17:
            assert curl(p, "right") < straight["right"] - 0.01, t
        if t < close - 0.18 or t > open_ + 0.13:
            assert curl(p, "right") == pytest.approx(straight["right"], abs=1e-4), t
        assert curl(p, "left") == pytest.approx(straight["left"], abs=1e-4), t


def test_right_arm_within_reach(keys):
    for t, p in zip(*keys):
        assert np.linalg.norm(p["rightHand"] - p["rightUpperArm"]) <= 0.97 * REACH, t


def test_feet_stay_planted_on_the_floor(keys):
    """Ankles don't move, at standing ankle height above the floor (the robot base is BENCH above it)."""
    pos = keys[1]
    for foot in ("leftFoot", "rightFoot"):
        a = np.array([p[foot] for p in pos])
        assert np.abs(a - a[0]).max() < 1e-3, foot
        assert a[0][1] == pytest.approx(-BENCH + AVATAR["ANKLE"], abs=1e-3)
