"""Constants mirrored between the Blender scripts and the web page must agree."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def constant(path, name):
    return float(re.search(rf"{name}\s*=\s*([0-9.]+)", (ROOT / path).read_text()).group(1))


def test_run_cycle_distance_matches():
    """woods.js derives the stride phase from distance / CYCLE_DIST; a mismatch makes feet slide."""
    assert constant("blender/scene_woods.py", "CYCLE_DIST") == constant("web/woods.js", "CYCLE_DIST")


def test_rail_gauge_matches():
    """The cart's wheels (blender) must sit on the rails main.js builds."""
    assert constant("blender/scene_cart.py", "RAIL_X") == constant("web/main.js", "RAIL_HALF_GAUGE")
