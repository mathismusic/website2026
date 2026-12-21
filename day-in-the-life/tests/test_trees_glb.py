"""The tree models the page scatters through the woods. Build first:  ./build.sh"""
import numpy as np
import pytest
from gltf_utils import _rotation_matrix, load, read

OLD = {  # variant: (height, footprint radius, triangles), measured before the new variants were added
    "Pine": (2.950, 0.900, 62), "Oak": (2.950, 1.156, 80), "Birch": (2.900, 0.624, 60), "Bush": (0.615, 0.402, 20),
}
NEW = {  # variant: (height range, footprint radius range, triangle budget); "~D across" -> radius D/2 - 0.05 .. D/2 + 0.1
    "TallPine": ((8.0, 10.0), (1.0, 1.4), 140),
    "Spruce": ((5.0, 6.0), (1.4, 1.8), 120),
    "Fern": ((0.5, 0.7), (0.35, 0.5), 70),
    "RockA": ((0.30, 0.40), (0.40, 0.55), 40),
    "RockB": ((0.45, 0.55), (0.25, 0.40), 40),
}


def indices(g, accessor_idx):
    acc = g.accessors[accessor_idx]
    view = g.bufferViews[acc.bufferView]
    dtype = np.dtype({5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[acc.componentType])
    start = (view.byteOffset or 0) + (acc.byteOffset or 0)
    return np.frombuffer(g.binary_blob()[start:start + acc.count * dtype.itemsize], dtype).reshape(-1, 3)


@pytest.fixture(scope="module")
def parts():
    """{variant: [part]}, each part a dict: name, world vertices (glTF Y-up), triangles, normals, colour, attributes."""
    g, out = load("trees"), {}
    for node in g.nodes:
        m = np.eye(4)
        m[:3, :3] = _rotation_matrix(node.rotation or [0, 0, 0, 1]) * np.array(node.scale or [1, 1, 1])
        m[:3, 3] = node.translation or [0, 0, 0]
        prims = g.meshes[node.mesh].primitives
        p = prims[0]
        out.setdefault(node.name.split("_")[0], []).append({
            "name": node.name, "primitives": len(prims), "indexed": p.indices is not None,
            "verts": read(g, p.attributes.POSITION) @ m[:3, :3].T + m[:3, 3],
            "normals": read(g, p.attributes.NORMAL) @ m[:3, :3].T,
            "tris": indices(g, p.indices),
            "color": tuple(g.materials[p.material].pbrMetallicRoughness.baseColorFactor[:3]),
            "attributes": {k for k, v in vars(p.attributes).items() if v is not None},
        })
    return out


def stats(variant_parts):
    """Height, footprint radius (max horizontal distance from the origin), triangle count, min y, footprint centre."""
    v = np.vstack([p["verts"] for p in variant_parts])
    lo, hi = v.min(0), v.max(0)
    return {"height": hi[1], "radius": np.hypot(v[:, 0], v[:, 2]).max(),
            "tris": sum(len(p["tris"]) for p in variant_parts),
            "min_y": lo[1], "centre": ((lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2)}


def test_variants_present(parts):
    """woods.js groups mesh nodes by the prefix before the first '_'; every part is named <Variant>_<part>."""
    assert set(parts) == set(OLD) | set(NEW)
    for variant, ps in parts.items():
        for p in ps:
            prefix, _, part = p["name"].partition("_")
            assert prefix == variant and part, p["name"]


@pytest.mark.parametrize("variant", OLD)
def test_existing_variants_unchanged(parts, variant):
    s, (height, radius, tris) = stats(parts[variant]), OLD[variant]
    assert s["height"] == pytest.approx(height, abs=1e-3)
    assert s["radius"] == pytest.approx(radius, abs=1e-3)
    assert s["tris"] == tris


@pytest.mark.parametrize("variant", NEW)
def test_new_variant_size_and_budget(parts, variant):
    s, ((h_lo, h_hi), (r_lo, r_hi), budget) = stats(parts[variant]), NEW[variant]
    assert h_lo <= s["height"] <= h_hi
    assert r_lo <= s["radius"] <= r_hi
    assert s["tris"] <= budget


@pytest.mark.parametrize("variant", list(OLD) + list(NEW))
def test_stands_on_ground_centred(parts, variant):
    """Origin at the ground centre: the page places each copy by its origin. (The Bush dips 1.5 cm below.)"""
    s = stats(parts[variant])
    assert abs(s["min_y"]) <= 0.02
    assert max(abs(c) for c in s["centre"]) < 0.15


def test_tall_pine_shows_its_trunk(parts):
    """The lowest tier starts well above the ground, so the bare trunk is visible under the crown."""
    crown = [p for p in parts["TallPine"] if p["name"] != "TallPine_trunk"]
    assert min(p["verts"][:, 1].min() for p in crown) >= 1.0
    assert "TallPine_trunk" in {p["name"] for p in parts["TallPine"]}


def test_rocks_are_distinct_greys(parts):
    (a,), (b,) = parts["RockA"], parts["RockB"]
    for c in (a["color"], b["color"]):
        assert max(c) - min(c) < 0.06  # grey: channels nearly equal
    assert max(abs(x - y) for x, y in zip(a["color"], b["color"])) > 0.05


def test_parts_merge_cleanly(parts):
    """woods.js merges every copy of a colour with mergeGeometries, which returns null unless all inputs are
    indexed and carry the same attributes; GLTFLoader turns a multi-primitive mesh into a group of children."""
    for p in (p for ps in parts.values() for p in ps):
        assert p["primitives"] == 1 and p["indexed"], p["name"]
        assert p["attributes"] == {"POSITION", "NORMAL", "TEXCOORD_0"}, p["name"]


def test_faces_point_outward(parts):
    """The toon material draws front faces only: every part is a closed surface wound counter-clockwise from
    outside (positive enclosed volume), and each triangle's exported normals agree with its winding."""
    for p in (p for ps in parts.values() for p in ps):
        a, b, c = (p["verts"][p["tris"][:, k]] for k in range(3))
        face = np.cross(b - a, c - a)
        assert np.einsum("ij,ij->i", a, face).sum() / 6 > 0, p["name"]
        for k in range(3):
            assert (np.einsum("ij,ij->i", face, p["normals"][p["tris"][:, k]]) > 0).all(), p["name"]
