"""web/main.js's ride timing constants against the data they stand for: the robot loop's crawl is solved from the
press and pour episodes' timings, and the lap from the piano passage (which the desk's typing loops on too)."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAIN = (ROOT / "web" / "main.js").read_text()
ASSETS = ROOT / "web" / "assets"


def const(name):
    return float(re.search(rf"\b{name} = ([\d.]+)", MAIN).group(1))


def demo(name):
    return json.loads((ASSETS / name).read_text())


def test_the_press_constants_match_its_episode():
    d = demo("robot_demo.json")
    assert const("PRESS_STACKED") == pytest.approx(d["transit"][1])
    assert const("PRESS_FROM") < d["transit"][0]  # you see it before the red cube starts moving


def test_the_pour_constants_match_its_episode():
    d = demo("pour_demo.json")
    assert const("POUR_LENGTH") == pytest.approx((d["frames"] - 1) / d["fps"])
    first_water = next(i for i, t in enumerate(d["jet_t"]) if t > 0) / d["fps"]
    assert const("POUR_FROM") < first_water  # all of the water is in view


def test_the_lap_is_the_piano_passage_and_the_typing_loop():
    assert const("LAP_TARGET") == pytest.approx(demo("piano_keys.json")["duration"])
    assert const("LAP_TARGET") == pytest.approx(demo("typing_keys.json")["duration"])
