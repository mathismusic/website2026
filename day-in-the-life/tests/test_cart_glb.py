"""Checks on the coaster cart. Build first:  ./build.sh"""
import numpy as np

from gltf_utils import load, nodes_by_name


def test_eye_marker_where_the_camera_sits():
    """The web camera reads this node; seated eye height ~1.12 m above the rails, slightly back."""
    g = load("cart")
    np.testing.assert_allclose(g.nodes[nodes_by_name(g)["Eye"]].translation, [0, 1.12, 0.15], atol=1e-6)


def test_rider_and_lap_bar_present():
    names = nodes_by_name(load("cart"))
    for part in ["LapBar", "RiderHandL", "RiderHandR", "RiderThighL", "RiderThighR", "Nose"]:
        assert part in names, part


def test_wheels_sit_on_the_rails():
    """Wheels at +-0.40 m (RAIL_HALF_GAUGE in web/main.js) and touching rail-top height (y = 0)."""
    g = load("cart")
    for i in range(4):
        x, y, _ = g.nodes[nodes_by_name(g)[f"Wheel{i}"]].translation
        assert abs(abs(x) - 0.40) < 1e-6 and abs(y - 0.06) < 1e-6  # wheel radius 0.06
