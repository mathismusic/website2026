"""The river's course in web/woods.js against the rest of the layout (web/main.js): it keeps clear of every scene,
and crosses the runner's trail and the coaster exactly twice each (the bridges are built where it crosses the trail).
Curves are compared as their control polygons, which the page's Catmull-Rom splines pass through.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WOODS = (ROOT / "web" / "woods.js").read_text()
MAIN = (ROOT / "web" / "main.js").read_text()
CHANNEL = float(re.search(r"CHANNEL = ([\d.]+)", (ROOT / "web" / "ground.js").read_text()).group(1))  # half the river's width


def points(name):
    block = re.search(rf"const {name} = \[(.*?)\];", WOODS, re.S).group(1)
    return np.array([[float(a), float(b)] for a, b in re.findall(r"\[(-?[\d.]+), (-?[\d.]+)\]", block)])


def track():
    """The track's control points; the corkscrew, whose own come from web/corkscrew.js, as the straight along its axis."""
    block = re.search(r"const TRACK = \[(.*?)\n\];", MAIN, re.S).group(1)
    before, after = (re.findall(r"p: \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]", part) for part in block.split("...Array.from"))
    x, z, length = map(float, re.search(r"CORKSCREW = \{ from: \[([\d.]+), [\d.]+, ([\d.]+)\], length: ([\d.]+)", MAIN).groups())
    plan = lambda points: [[float(x), float(z)] for x, _, z in points]
    return np.array(plan(before) + [[x, z], [x - length, z]] + plan(after))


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


def test_river_keeps_clear_of_every_scene():
    river = points("RIVER")
    for name, pos in scenes().items():
        assert dist_to_polyline(pos, river) > CHANNEL + 1.0, name  # the reader sits closest: on the pond's bank


def test_river_crosses_the_trail_twice_and_the_track_twice():
    river, trail, loop = points("RIVER"), points("TRAIL"), track()
    trail, loop = np.vstack([trail, trail[:1]]), np.vstack([loop, loop[:1]])  # both are closed loops
    assert crossings(river, trail) == 2
    assert crossings(river, loop) == 2


def test_the_river_runs_out_of_sight_at_both_ends():
    """Both ends lie well past the trees that close the view (their models give way to billboards TREE_RANGE away)."""
    river = points("RIVER")
    tree_range = float(re.search(r"TREE_RANGE = ([\d.]+)", WOODS).group(1))
    loop = track()
    assert min(np.linalg.norm(loop - end, axis=1).min() for end in (river[0], river[-1])) > tree_range
