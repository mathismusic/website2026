"""Checks on the coaster cart, and on the rider's pose in it. Build first:  ./build.sh"""
import numpy as np
import pytest

from gltf_utils import load, nodes_by_name, skin_vertices, skinned_meshes, world_matrices

GRIP = (0.20, 0.665, -0.13)  # GRIP in blender/scene_cart.py, in glTF axes; the bar runs along x
GRIP_RADIUS = 0.0165


def test_eye_marker_where_the_camera_sits():
    """The web camera reads this node; seated eye height ~1.12 m above the rails, slightly back."""
    g = load("cart")
    np.testing.assert_allclose(g.nodes[nodes_by_name(g)["Eye"]].translation, [0, 1.12, 0.15], atol=1e-6)


def test_lap_bar_present():
    assert "LapBar" in nodes_by_name(load("cart"))


def test_wheels_sit_on_the_rails():
    """Wheels at +-0.40 m (RAIL_HALF_GAUGE in web/main.js) and touching rail-top height (y = 0)."""
    g = load("cart")
    for i in range(4):
        x, y, _ = g.nodes[nodes_by_name(g)[f"Wheel{i}"]].translation
        assert abs(abs(x) - 0.40) < 1e-6 and abs(y - 0.06) < 1e-6  # wheel radius 0.06


@pytest.fixture(scope="module")
def rider():
    return load("avatar")


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_rider_s_hands_close_round_the_grips(rider, side):
    """Every finger's skin rests on the rubber: none hovers off it or passes through it."""
    _, joints, weights, skin = skinned_meshes(rider)["Body"]
    names = [rider.nodes[j].name for j in rider.skins[skin].joints]
    bone = np.array(names)[joints[np.arange(len(joints)), weights.argmax(1)]]
    from_axis = np.hypot(*(skin_vertices(rider, "Body", "ride") - GRIP)[:, 1:].T)  # the bar runs along x
    for finger in ("Index", "Middle", "Ring", "Little", "Thumb"):
        nearest = from_axis[np.char.startswith(bone, side + finger)].min()
        assert GRIP_RADIUS - 0.0025 < nearest < GRIP_RADIUS + 0.0015, finger
    assert from_axis[bone == side + "Hand"].min() > GRIP_RADIUS - 0.004  # the palm gives a little more


def test_the_rider_s_eyes_are_where_the_camera_is(rider):
    eyes = skin_vertices(rider, "Eyes", "ride").mean(0)
    np.testing.assert_allclose(eyes, [0, 1.12, 0.15], atol=0.08)


def test_the_rider_s_feet_rest_on_the_floor(rider):
    assert skin_vertices(rider, "Shoes", "ride")[:, 1].min() == pytest.approx(0.19, abs=0.015)
