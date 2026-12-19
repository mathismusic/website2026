"""The tree models the page scatters through the woods. Build first:  ./build.sh"""
from gltf_utils import load, nodes_by_name


def test_variants_present():
    """woods.js groups parts by the prefix before '_'; every variant needs at least one part."""
    variants = {name.split("_")[0] for name in nodes_by_name(load("trees"))}
    assert variants == {"Pine", "Oak", "Birch", "Bush"}
