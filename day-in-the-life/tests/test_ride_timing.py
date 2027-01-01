"""web/main.js's ride timing constants against the data they stand for: the robot loop's crawl is solved from the
press and pour episodes' timings, the lap from the runner's trail; the piano and the typing keep clocks of their own."""
import json
import re
from pathlib import Path

import pytest

from gltf_utils import duration, load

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


def test_the_piano_and_the_typing_loop_on_their_own_clocks_seamlessly():
    """The keys, and the hands on them, share one length, so they stay together however often they loop; the lap is another."""
    avatar = load("avatar")
    for clip, keys in (("piano", "piano_keys.json"), ("typing", "typing_keys.json")):
        assert duration(avatar, clip) == pytest.approx(demo(keys)["duration"], abs=1 / 24)


def test_the_lap_is_the_runner_twice_round_the_trail_at_a_six_minute_mile():
    assert "const LAP_TARGET = RUNNER_LAPS * trailLength / V_RUN;" in MAIN
    assert "const V_RUN = 1609.344 / 360;" in MAIN and const("RUNNER_LAPS") == 2
