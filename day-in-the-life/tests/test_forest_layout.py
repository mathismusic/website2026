"""The river's course in web/woods.js against the rest of the layout (web/main.js): it keeps clear of every scene,
and crosses the runner's trail and the coaster exactly twice each (the bridges and the trestles are built where
they cross). Curves are compared as their control polygons, which the page's Catmull-Rom splines pass through.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WOODS = (ROOT / "web" / "woods.js").read_text()
MAIN = (ROOT / "web" / "main.js").read_text()


def points(name):
    block = re.search(rf"const {name} = \[(.*?)\];", WOODS, re.S).group(1)
    return np.array([[float(a), float(b)] for a, b in re.findall(r"\[(-?[\d.]+), (-?[\d.]+)\]", block)])


def track():
    block = re.search(r"const TRACK = \[(.*?)\n\];", MAIN, re.S).group(1)
    return np.array([[float(x), float(z)] for x, _, z in re.findall(r"p: \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]", block)])


def scenes():
    return {m[0]: np.array([float(m[1]), float(m[2])])
            for m in re.findall(r"^\s*\{ id: '(\w+)'.*?position: \[(-?[\d.]+), -?[\d.]+, (-?[\d.]+)\]", MAIN, re.M)}


def dist_to_polyline(p, poly):
    a, b = poly[:-1], poly[1:]
    t = np.clip(((p - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
    return np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1).min()


def crossings(p, q):
    """How many times polyline p crosses polyline q (proper segment intersections)."""
    n = 0
    for a, b in zip(p[:-1], p[1:]):
        for c, d in zip(q[:-1], q[1:]):
            r, s = b - a, d - c
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-12:
                continue
            t = ((c - a)[0] * s[1] - (c - a)[1] * s[0]) / den
            u = ((c - a)[0] * r[1] - (c - a)[1] * r[0]) / den
            n += 0 <= t < 1 and 0 <= u < 1
    return n


RIVER_WIDTH = float(re.search(r"RIVER_WIDTH = ([\d.]+)", WOODS).group(1))


def test_river_keeps_clear_of_every_scene():
    river = points("RIVER")
    for name, pos in scenes().items():
        assert dist_to_polyline(pos, river) > RIVER_WIDTH / 2 + 1.0, name  # the reader sits closest: on the pond's bank


def test_river_crosses_the_trail_twice_and_the_track_twice():
    river, trail, loop = points("RIVER"), points("TRAIL"), track()
    trail, loop = np.vstack([trail, trail[:1]]), np.vstack([loop, loop[:1]])  # both are closed loops
    assert crossings(river, trail) == 2
    assert crossings(river, loop) == 2


def test_the_river_runs_out_of_sight_at_both_ends():
    """Both ends lie beyond the fog's far distance from the middle of the ride, so the river never visibly ends."""
    river = points("RIVER")
    fog_far = float(re.search(r"new THREE\.Fog\(SKY, [\d.]+, ([\d.]+)\)", MAIN).group(1))
    middle = np.array([-1.0, 4.0])
    assert np.linalg.norm(river[0] - middle) > 0.5 * fog_far and np.linalg.norm(river[-1] - middle) > 0.5 * fog_far
