"""What tools/pack_assets.mjs makes of the models: the page finds everything it looks up, and the downloads stay small."""
import re

import pytest
from pygltflib import GLTF2

from gltf_utils import ASSETS, MODELS

NAMES = sorted(p.stem for p in MODELS.glob("*.glb"))
MAIN = (ASSETS.parent / "main.js").read_text()


def both(name):
    return GLTF2().load(str(MODELS / f"{name}.glb")), GLTF2().load(str(ASSETS / f"{name}.glb"))


def used_attributes(g):
    """{node: attributes of its mesh}: what a material may draw with, texture coordinates included."""
    return {n.name: [sorted(k for k, v in vars(p.attributes).items() if v is not None) for p in g.meshes[n.mesh].primitives]
            for n in g.nodes if n.mesh is not None}


@pytest.mark.parametrize("name", NAMES)
def test_every_node_is_kept_where_it_was(name):
    """The page poses nodes by name and draws on meshes that have no texture of their own (the desk's Screen)."""
    model, packed = both(name)
    place = lambda g: {n.name: (n.translation or [0, 0, 0], n.rotation or [0, 0, 0, 1], n.scale or [1, 1, 1]) for n in g.nodes}
    a, b = place(model), place(packed)
    assert a.keys() == b.keys()
    for node in a:
        for u, v in zip(a[node], b[node]):
            assert v == pytest.approx(u, abs=1e-5), node
    assert used_attributes(model) == used_attributes(packed)


@pytest.mark.parametrize("name", NAMES)
def test_every_clip_is_kept_whole(name):
    model, packed = both(name)
    lengths = lambda g: {a.name: max(g.accessors[s.input].max[0] for s in a.samplers) for a in g.animations}
    assert lengths(packed) == pytest.approx(lengths(model), abs=1e-4)


def test_the_page_finds_the_nodes_it_looks_up():
    nodes = {n.name for name in NAMES for n in both(name)[1].nodes}
    wanted = set(re.findall(r"getObjectByName\('([^']+)'\)", MAIN)) | set(re.findall(r"^\s*\{ id: .*?look: '([^']+)'", MAIN, re.M))
    assert len(wanted) > 10 and wanted <= nodes, wanted - nodes


def test_the_whole_download_stays_under_20_mb():
    assert sum(p.stat().st_size for p in ASSETS.rglob("*") if p.is_file()) < 20e6


def test_the_page_preloads_exactly_its_own_modules():
    """A module missing from the list is found only once the one importing it has arrived; a stale entry is a failed download."""
    preloaded = set(re.findall(r'modulepreload" href="([^":/]+)"', (ASSETS.parent / "index.html").read_text()))
    assert preloaded == {p.name for p in ASSETS.parent.glob("*.js")}
