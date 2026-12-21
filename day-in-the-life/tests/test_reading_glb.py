"""Checks on the reading scene: the avatar's 'reading' clip and the animated props. Build first:  ./build.sh"""
import numpy as np
import pytest

from gltf_utils import (channel_keys, clip, duration, joint_positions, load, loop_closed, nodes_by_name, read,
                        skin_vertices, skinned_meshes, world_matrices)

KEYS = 241  # 240-frame loop + closing frame
BLANKET_TOP = 0.01
MUG_REST = [0.27, 0.055, -0.62]  # Blender (0.27, 0.62, 0.055) in glTF Y-up


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def props():
    return load("reading")


def prop_keys(g, clip_name, node, path):
    anim, idx = clip(g, clip_name), nodes_by_name(g)[node]
    ch = next(c for c in anim.channels if c.target.node == idx and c.target.path == path)
    return read(g, anim.samplers[ch.sampler].output)


def test_reading_clip_loops(avatar):
    assert duration(avatar, "reading") == pytest.approx(10.0)
    for bone in ["rightUpperArm", "rightLowerArm", "rightHand", "head"]:
        q = channel_keys(avatar, "reading", bone)
        assert len(q) == KEYS, bone
        assert np.ptp(q, axis=0).max() > 1e-2, f"{bone} does not move"
        assert loop_closed(q), bone


def test_props_present_and_in_step_with_the_reader(avatar, props):
    """The page plays every clip in reading.glb at the same time as the avatar's 'reading' clip."""
    assert {"Blanket", "BookHalfL", "BookHalfR", "PageHinge", "Page", "Mug"} <= set(nodes_by_name(props))
    assert sorted(a.name for a in props.animations) == ["reading_mug", "reading_page"]
    for a in props.animations:
        assert duration(props, a.name) == pytest.approx(duration(avatar, "reading"))


def test_mug_at_rest_at_both_ends(props):
    t = prop_keys(props, "reading_mug", "Mug", "translation")
    assert len(t) == KEYS
    np.testing.assert_allclose(t[0], MUG_REST, atol=1e-5)
    np.testing.assert_allclose(t[-1], MUG_REST, atol=1e-5)
    assert np.linalg.norm(t - MUG_REST, axis=1).max() > 0.3  # it does travel to the mouth


def test_page_turns_and_resets(props):
    rot = prop_keys(props, "reading_page", "PageHinge", "rotation")
    scale = prop_keys(props, "reading_page", "PageHinge", "scale")
    assert loop_closed(rot)
    np.testing.assert_allclose(scale[0], scale[-1], atol=1e-6)
    assert scale.min() >= 1e-3 - 1e-6  # collapses to 1 mm, never 0 (a singular matrix breaks normals)
    angle = 2 * np.degrees(np.arccos(np.clip(np.abs(rot[:, 3]), 0, 1)))
    assert angle.max() > 179  # the page goes all the way over


def test_no_joint_below_the_blanket(avatar):
    """Bone nodes only (VRM names are lower camelCase; the Avatar root and mesh nodes are capitalised)."""
    lowest = min(p[1] for k in range(0, KEYS, 4)
                 for name, p in joint_positions(avatar, "reading", k).items() if name[0].islower())
    assert lowest > BLANKET_TOP


def test_reader_lies_on_the_blanket(avatar):
    """Mesh contact through the clip: no vertex of any part goes through the blanket, and the trousers (pelvis and
    legs) lie on it."""
    parts = list(skinned_meshes(avatar))
    lowest, trousers = [], []
    for k in range(0, KEYS, 8):
        m = world_matrices(avatar, "reading", k)
        lowest.append(min(skin_vertices(avatar, n, mats=m)[:, 1].min() for n in parts))
        trousers.append(skin_vertices(avatar, "Outfit", mats=m)[:, 1].min())
    assert min(lowest) >= BLANKET_TOP - 0.003
    assert max(trousers) <= BLANKET_TOP + 0.01
