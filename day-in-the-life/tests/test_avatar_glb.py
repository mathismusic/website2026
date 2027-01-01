"""Checks on the shared avatar and its clips. Build first:  ./build.sh"""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gltf_utils import (ASSETS, AVATAR, VRM_REQUIRED, channel_keys, duration, joint_positions, load, loop_closed,
                        nodes_by_name, read_any, skin_vertices, skinned_meshes, source_constants, world_matrices)

TYPING_BONES = ["leftLowerArm", "rightLowerArm", "leftHand", "rightHand", "head", "chest"]
ENDS = ["leftHand", "rightHand", "leftFoot", "rightFoot"]  # node origins = wrists and ankles
ASCENT_KEYS = 393  # 392 frames + the final one
# Moves 4-13 of the ascent move exactly one limb at a time (frames 60-268 of the schedule
# in blender/scene_boulder.py); update this if the schedule changes.
ONE_LIMB_AT_A_TIME = range(60, 268)
FINGERS = {"ThumbMetacarpal": "Hand", "ThumbProximal": "ThumbMetacarpal", "ThumbDistal": "ThumbProximal"}
for _f in ("Index", "Middle", "Ring", "Little"):  # bone: parent (VRM 1.0 names): a three-bone chain per finger
    FINGERS.update({_f + "Proximal": "Hand", _f + "Intermediate": _f + "Proximal", _f + "Distal": _f + "Intermediate"})
# The skeleton every clip and the page rely on: bone -> parent (47 bones: the original 25 with their names and parents,
# Index chain included, plus the Distal, Middle, Ring and Little bones).
SKELETON = {"hips": "Avatar", "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck"}
for _s in ("left", "right"):
    SKELETON.update({_s + "UpperArm": "chest", _s + "LowerArm": _s + "UpperArm", _s + "Hand": _s + "LowerArm",
                     _s + "UpperLeg": "hips", _s + "LowerLeg": _s + "UpperLeg", _s + "Foot": _s + "LowerLeg",
                     **{_s + b: _s + p for b, p in FINGERS.items()}})
SKINNED = ["Body", "Eyes", "Hair", "Head", "Lashes", "Outfit", "Shoes"]  # parts the skeleton deforms
LEG = AVATAR["UPPER_LEG"] + AVATAR["LOWER_LEG"]
STAND = source_constants("scene_boulder.py")["STAND"]  # standing hips-to-ankle / leg length on the boulder
PAD_TOP = source_constants("scene_boulder.py")["PAD_TOP"]


def toe(m, side):
    """Toe tip (the Foot bone's tail: bone nodes have local Y along the bone) from world matrices."""
    return (m[side + "Foot"] @ [0, AVATAR["FOOT"], 0, 1])[:3]


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def ascent(avatar):
    return [joint_positions(avatar, "ascent", k) for k in range(ASCENT_KEYS)]


def test_vrm_humanoid_bones_present(avatar):
    assert [b for b in VRM_REQUIRED if b not in nodes_by_name(avatar)] == []


def test_skeleton_names_and_hierarchy(avatar):
    names = nodes_by_name(avatar)
    parent = {avatar.nodes[c].name: n.name for n in avatar.nodes for c in (n.children or [])}
    assert {b: parent.get(b) for b in SKELETON} == SKELETON
    bones = {avatar.nodes[j].name for j in avatar.skins[0].joints}
    assert len(avatar.skins) == 1 and bones == set(SKELETON)


def test_rigid_parts_ride_on_the_head(avatar):
    """Glasses and the teleop headset (main.js toggles 'Headset') are children of the head bone."""
    names = nodes_by_name(avatar)
    children = {avatar.nodes[c].name for c in avatar.nodes[names["head"]].children or []}
    assert {"Glasses", "Headset"} <= children


def test_parts_are_skinned_with_at_most_4_normalised_weights(avatar):
    meshes = skinned_meshes(avatar)
    assert sorted(meshes) == SKINNED
    for name, (pos, joints, weights, _) in meshes.items():
        prims = avatar.meshes[avatar.nodes[nodes_by_name(avatar)[name]].mesh].primitives
        assert all(getattr(p.attributes, "JOINTS_1", None) is None for p in prims), name  # one set of 4 influences
        assert weights.shape[1] == 4 and weights.min() >= 0, name
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-3, err_msg=name)
        assert joints.max() < len(SKELETON), name


def test_sleeves_and_cuffs_are_shirt_fabric(avatar):
    """Every sleeve vertex samples the pale chambray, not the denim blue that fills the texture's empty space."""
    part = avatar.meshes[[m.name for m in avatar.meshes].index("Outfit")].primitives[0]
    texture = avatar.textures[avatar.materials[part.material].pbrMetallicRoughness.baseColorTexture.index]
    view = avatar.bufferViews[avatar.images[texture.source].bufferView]
    pixels = np.asarray(Image.open(io.BytesIO(avatar.binary_blob()[view.byteOffset:view.byteOffset + view.byteLength])))
    uv = (read_any(avatar, part.attributes.TEXCOORD_0) * pixels.shape[0]).astype(int)
    _, joints, weights, skin = skinned_meshes(avatar)["Outfit"]
    bone = [avatar.nodes[j].name for j in avatar.skins[skin].joints]
    sleeve = np.isin(joints[np.arange(len(joints)), weights.argmax(1)], [bone.index("leftLowerArm"), bone.index("rightLowerArm")])
    red, blue = pixels[uv[sleeve, 1], uv[sleeve, 0]][:, [0, 2]].astype(float).T
    assert (blue / red < 1.6).mean() > 0.98


def test_rest_pose_is_1_83_m_standing_on_the_soles(avatar):
    """Top of the scalp (the head mesh; hair sits on top) 1.83 m above the shoe soles, which touch the ground."""
    top = skin_vertices(avatar, "Head")[:, 1].max()
    soles = skin_vertices(avatar, "Shoes")[:, 1].min()
    assert soles == pytest.approx(0, abs=2e-3)
    assert top - soles == pytest.approx(1.83, abs=0.02)


def test_mesh_moves_with_the_skeleton(avatar):
    """Posed vertices follow their bones: the right hand's skin stays within a hand's length of the rightHand
    node in a reaching teleop frame, far from where it is at rest."""
    pos, joints, weights, skin = skinned_meshes(avatar)["Body"]
    joint_names = [avatar.nodes[j].name for j in avatar.skins[skin].joints]
    hand = joints[:, 0] == joint_names.index("rightHand")
    key = 40
    m = world_matrices(avatar, "teleop", key)
    posed = skin_vertices(avatar, "Body", mats=m)[hand]
    assert np.linalg.norm(posed - m["rightHand"][:3, 3], axis=1).max() < AVATAR["HAND"] + 0.02
    assert np.linalg.norm(posed.mean(0) - pos[hand].mean(0)) > 0.3


def test_web_size(avatar):
    assert (ASSETS / "avatar.glb").stat().st_size < 8e6


def test_finger_bones_hang_off_the_hands(avatar):
    names = nodes_by_name(avatar)
    for side in ("left", "right"):
        for bone, parent in FINGERS.items():
            assert names[side + bone] in avatar.nodes[names[side + parent]].children, side + bone


@pytest.mark.parametrize("clip", ["ascent", "reading"])  # run: loose fists (test_run_cycle.py); typing, piano: hand_ik
def test_other_clips_keep_the_fingers_straight(avatar, clip):
    """Without a grip the fingers follow the hand: every finger key is the bone's rest rotation."""
    names = nodes_by_name(avatar)
    for side in ("left", "right"):
        for bone in FINGERS:
            rest = np.array(avatar.nodes[names[side + bone]].rotation or [0, 0, 0, 1])
            q = channel_keys(avatar, clip, side + bone)
            assert np.minimum(np.abs(q - rest).max(1), np.abs(q + rest).max(1)).max() < 1e-6, (clip, side + bone)


def test_rest_pose_is_standing_y_up(avatar):
    """Rest hips at ankle height + leg length, on glTF's +Y."""
    hips = avatar.nodes[nodes_by_name(avatar)["hips"]]
    np.testing.assert_allclose(hips.translation, [0, AVATAR["ANKLE"] + LEG, 0], atol=1e-6)


def test_clips_and_durations(avatar):
    assert sorted(a.name for a in avatar.animations) == ["ascent", "piano", "reading", "ride", "run", "teleop", "typing"]
    assert duration(avatar, "typing") == pytest.approx(38.8, abs=1 / 24)  # its loop (tests/test_typing_clip.py)
    assert duration(avatar, "piano") == pytest.approx(38.8, abs=1 / 24)   # the passage (tests/test_piano_clip.py)
    assert duration(avatar, "ascent") == pytest.approx((ASCENT_KEYS - 1) / 24)
    assert duration(avatar, "run") == pytest.approx(16 / 24)
    demo = json.loads((Path(__file__).resolve().parent.parent / "web" / "assets" / "teleop_demo.json").read_text())
    assert duration(avatar, "teleop") == pytest.approx((demo["frames"] - 1) / demo["fps"], abs=1 / 24)


def test_typing_moves_and_ends_where_it_starts(avatar):
    """A loop of typing at the clip rate, the arms and head moving, the hands back at rest on the home row at the end."""
    for bone in TYPING_BONES:
        q = channel_keys(avatar, "typing", bone)
        assert len(q) in (2, round(38.8 * 24) + 1), bone  # every key (or two, for a bone that never turns)
    for bone in ["leftHand", "rightHand", "leftIndexProximal", "rightIndexIntermediate"]:
        assert np.ptp(channel_keys(avatar, "typing", bone), axis=0).max() > 1e-2, f"{bone} does not move"
    start, end = joint_positions(avatar, "typing", 0), joint_positions(avatar, "typing", round(38.8 * 24))
    for bone in ("leftHand", "rightHand"):
        assert np.linalg.norm(start[bone] - end[bone]) < 0.005, bone


def key_outlines(g):
    """Every key cap's footprint in the desk scene, (x0, x1, z0, z1) glTF, from desk.glb: the keyboard's children
    (one per key, at its cap's top centre) and their meshes' bounds."""
    names = {n.name: i for i, n in enumerate(g.nodes)}
    board = g.nodes[names["keyboard"]]
    base = np.array(board.translation or [0, 0, 0])
    out = []
    for c in board.children or []:
        node = g.nodes[c]
        acc = g.accessors[g.meshes[node.mesh].primitives[0].attributes.POSITION]
        lo, hi = base + node.translation + acc.min, base + node.translation + acc.max
        out.append((lo[0], hi[0], lo[2], hi[2]))
    return out


DESK = source_constants("scene_desk.py")
PAD = 0.004  # m: a fingertip's pad reaches this far below its tip point (the distal bone's end) at a typing angle


def test_typing_sits_on_the_seat_with_the_hands_on_the_keys(avatar):
    """Mesh contacts through the clip (every 8th key): the trousers rest on the chair seat (never through it), and the
    finger pads come down onto the key caps (their outlines read from desk.glb) and no further into them than a pressed
    key goes down (TRAVEL) plus the fingertip's pad below its tip point (PAD). glTF is (x, height, -depth)."""
    outlines = key_outlines(load("desk"))
    seat_low, key_low = [], []
    for k in range(0, round(38.8 * 24) + 1, 8):
        m = world_matrices(avatar, "typing", k)
        lower = np.vstack([skin_vertices(avatar, n, mats=m) for n in ("Outfit", "Body")])
        on_seat = (np.abs(lower[:, 0]) < 0.23) & (-lower[:, 2] > -0.24) & (-lower[:, 2] < 0.20) & (lower[:, 1] < 0.7)
        seat_low.append(lower[on_seat, 1].min())
        body = skin_vertices(avatar, "Body", mats=m)
        over = np.zeros(len(body), bool)
        for x0, x1, z0, z1 in outlines:
            over |= (body[:, 0] >= x0) & (body[:, 0] <= x1) & (body[:, 2] >= z0) & (body[:, 2] <= z1)
        key_low.append(body[over, 1].min() if over.any() else np.inf)
    assert DESK["SEAT_TOP"] - 0.003 <= min(seat_low) and max(seat_low) <= DESK["SEAT_TOP"] + 0.01
    assert DESK["KEY_TOP"] - DESK["TRAVEL"] - PAD <= min(key_low) <= DESK["KEY_TOP"] + 0.01


def test_ascent_starts_standing_on_the_pad(avatar):
    """Toe tips TOE_HEIGHT above the 0.10 m pad (the shoe soles on it), legs straight but not locked."""
    m = world_matrices(avatar, "ascent", 0)
    for side in ("left", "right"):
        assert toe(m, side)[1] == pytest.approx(PAD_TOP + AVATAR["TOE_HEIGHT"], abs=1e-3)
        assert m["hips"][1, 3] - m[side + "Foot"][1, 3] == pytest.approx(STAND * LEG, abs=2e-3)


def test_ascent_ends_standing_on_top(ascent):
    end = ascent[-1]
    ankles = (end["leftFoot"][1] + end["rightFoot"][1]) / 2
    assert ankles > 2.7                                   # up on the boulder (top ~2.75 m)
    assert end["hips"][1] - ankles == pytest.approx(STAND * LEG, abs=2e-3)  # standing, legs not locked
    assert end["hips"][1] - ascent[0]["hips"][1] > 2.5


def test_ascent_has_no_pops(ascent):
    """Largest joint move between consecutive frames; an IK flip shows up as ~0.3 m."""
    jump = max(np.linalg.norm(b[n] - a[n]) for a, b in zip(ascent, ascent[1:]) for n in a)
    assert jump < 0.12


def test_ascent_always_holding_on(ascent):
    """Something always stays planted, and while climbing, three limbs hold still while one moves."""
    for k, (a, b) in enumerate(zip(ascent, ascent[1:])):
        still = sum(np.linalg.norm(b[e] - a[e]) < 1e-4 for e in ENDS)
        assert still >= (3 if k in ONE_LIMB_AT_A_TIME else 1), (k, still)


def test_run_loops(avatar):
    for bone in ["leftUpperLeg", "rightUpperLeg", "leftLowerArm", "hips"]:
        q = channel_keys(avatar, "run", bone)
        assert len(q) == 17, bone  # 16-frame cycle + closing frame
        assert loop_closed(q), bone


@pytest.mark.parametrize("scene", ["desk", "boulder"])
def test_scene_files_are_props_only(scene):
    g = load(scene)
    assert "hips" not in nodes_by_name(g)
    assert not g.animations
