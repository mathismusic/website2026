"""Checks on the run clip (a 6:00 mile, blender/scene_woods.py). Build first:  ./build.sh"""
import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pytest

from scipy.spatial import Delaunay

from gltf_utils import (AVATAR, _rotation_matrix, channel_keys, clip, duration, load, nodes_by_name, read,
                        skin_vertices, skinned_meshes)
from gltf_utils import world_matrices as rest_and_clip_matrices

SOURCE = (Path(__file__).resolve().parent.parent / "blender" / "scene_woods.py").read_text()
const = lambda name: float(re.search(rf"^{name}\s*=\s*([0-9.]+)", SOURCE, re.M).group(1))
RUN_FRAMES, CYCLE_DIST, STANCE = int(const("RUN_FRAMES")), const("CYCLE_DIST"), const("STANCE")
FPS, FOOT, G = 24, AVATAR["FOOT"], 9.81
DT = 1 / FPS
SPEED = CYCLE_DIST / (RUN_FRAMES * DT)
TOE_Z = AVATAR["TOE_HEIGHT"]  # toe tip height when planted (the shoe sole on the ground)
# Fingerprints of the other clips' keys: work on the run must not change them. Re-pinned 2026-12-20 for the realistic
# 1.83 m body (every bone length changed, all clips re-solved) and its separate finger chains (new channels); typing
# again for the lap-long, plan-driven typing clip (tests/test_typing_clip.py), and again when the desk caption it types
# changed. Their contacts are checked in their own tests.
OTHER_CLIPS = {"typing": "f723a4b65091374a", "ascent": "0afdac0e41e5b140",
               "reading": "de42fac6cc8eab4b", "teleop": "97d81ebed6bd73d4"}


def world_matrices(g, clip_name, key):
    """World 4x4 (glTF Y-up) of every node at keyframe `key` of a clip."""
    trs = {i: [np.array(n.translation or [0, 0, 0]), np.array(n.rotation or [0, 0, 0, 1])] for i, n in enumerate(g.nodes)}
    anim = clip(g, clip_name)
    for c in anim.channels:
        if c.target.path in ("translation", "rotation"):
            values = read(g, anim.samplers[c.sampler].output)
            trs[c.target.node][c.target.path == "rotation"] = values[min(key, len(values) - 1)]
    parent = {c: i for i, n in enumerate(g.nodes) for c in (n.children or [])}

    def world(i):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = _rotation_matrix(trs[i][1]), trs[i][0]
        return world(parent[i]) @ m if i in parent else m

    return {n.name: world(i) for i, n in enumerate(g.nodes)}


def phase(key, side):
    """Each foot's own phase at a key: the right foot lands at 0, the left at 0.5."""
    return (key / RUN_FRAMES + (0.5 if side == "left" else 0)) % 1


@pytest.fixture(scope="module")
def avatar():
    return load("avatar")


@pytest.fixture(scope="module")
def keys(avatar):
    return [world_matrices(avatar, "run", k) for k in range(RUN_FRAMES + 1)]


def pos(m, name):
    return m[name][:3, 3]


def toe(m, side):
    return (m[side + "Foot"] @ [0, FOOT, 0, 1])[:3]  # bone nodes have local Y along the bone


def angle(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def sweep_errors(toes):
    """(worst speed error, worst height error) of a planted toe over consecutive stance keys. The avatar faces glTF -Z,
    so backward is +Z."""
    speed = max(abs((b[2] - a[2]) / DT - SPEED) for a, b in zip(toes, toes[1:]))
    return speed, max(abs(t[1] - TOE_Z) for t in toes)


def test_cycle_is_180_steps_a_minute_at_a_6_minute_mile(avatar):
    assert RUN_FRAMES == 16 and duration(avatar, "run") == pytest.approx(RUN_FRAMES / FPS)
    assert 2 * 60 / (RUN_FRAMES * DT) == pytest.approx(180)  # two steps per cycle
    assert CYCLE_DIST == 2.98
    assert SPEED == pytest.approx(1609.344 / 360, abs=1e-3)  # 4.47 m/s


@pytest.mark.parametrize("side", ["right", "left"])
def test_planted_toe_stays_put_on_the_ground(keys, side):
    """While a foot is down its toe slides back under the hips at exactly the running speed and at ground height, so
    the page, moving the body forward at the same speed, leaves it still in the world."""
    stance = [k for k in range(RUN_FRAMES) if phase(k, side) <= STANCE]
    assert len(stance) == 5  # keys 0-4 (right) / 8-12 (left): 4 intervals
    speed_err, height_err = sweep_errors([toe(keys[k], side) for k in stance])
    assert speed_err < 1e-3 and height_err < 1e-4


def test_sweep_check_catches_a_sliding_foot(keys):
    """Test of the test: nudge one planted key by 5 mm and the sweep check must notice."""
    toes = [toe(keys[k], "right") for k in range(5)]
    toes[2] = toes[2] + [0, 0, 0.005]
    assert sweep_errors(toes)[0] > 1e-3


def test_feet_never_below_the_ground(keys):
    for k, m in enumerate(keys):
        for side in ("left", "right"):
            assert toe(m, side)[1] >= TOE_Z - 1e-4, (k, side)


def test_flight_phase_between_steps(keys):
    """A foot is on the ground at exactly its stance keys; both are off for the rest (1 - 2 STANCE of the cycle, to
    within the key spacing), and the hips fly a free-fall arc then."""
    down = lambda k, side: abs(toe(keys[k], side)[1] - TOE_Z) < 1e-4
    for side in ("left", "right"):
        assert [k for k in range(RUN_FRAMES) if down(k, side)] == [k for k in range(RUN_FRAMES) if phase(k, side) <= STANCE]
    flight = [k for k in range(RUN_FRAMES) if not down(k, "left") and not down(k, "right")]
    assert abs(len(flight) / RUN_FRAMES - (1 - 2 * STANCE)) < 2 / RUN_FRAMES
    hips, half = [pos(m, "hips")[1] for m in keys], RUN_FRAMES // 2
    in_air = lambda k: (k % half) / RUN_FRAMES >= STANCE or k % half == 0  # takeoff .. next landing (keys 5-8, 13-16)
    triples = [k for k in range(RUN_FRAMES - 1) if in_air(k) and in_air(k + 1) and in_air(k + 2) and (k + 1) % half]
    assert len(triples) == 4
    for k in triples:
        assert hips[k] - 2 * hips[k + 1] + hips[k + 2] == pytest.approx(-G * DT * DT, abs=1e-5), k


def test_hips_bob_6_to_8_cm_lowest_in_stance(keys):
    z = np.array([pos(m, "hips")[1] for m in keys[:-1]])
    assert 0.05 <= np.ptp(z) <= 0.09
    assert phase(int(z.argmin()), "right") % 0.5 <= STANCE  # lowest while a foot is down
    assert phase(int(z.argmax()), "right") % 0.5 > STANCE   # highest in flight


def test_knee_drive_and_heel_recovery(keys):
    """Swing thigh reaches 55-70 deg forward of vertical; the knee folds past 110 deg so the heel comes up behind."""
    for side in ("left", "right"):
        thigh, knee = [], []
        for m in keys:
            hip, kn, ank = pos(m, side + "UpperLeg"), pos(m, side + "LowerLeg"), pos(m, side + "Foot")
            d = kn - hip
            thigh.append(math.degrees(math.atan2(-d[2], -d[1])))  # forward = glTF -Z
            knee.append(180 - angle(hip - kn, ank - kn))
        assert 55 <= max(thigh) <= 70, side
        assert max(knee) >= 110, side


def elbow_angles(keys, side):
    return [angle(pos(m, side + "UpperArm") - pos(m, side + "LowerArm"), pos(m, side + "Hand") - pos(m, side + "LowerArm"))
            for m in keys]


@pytest.mark.parametrize("side", ["right", "left"])
def test_elbows_bent_about_90(keys, side):
    assert all(80 <= a <= 100 for a in elbow_angles(keys, side))


def test_elbow_check_catches_a_straight_arm(keys):
    """Test of the test: a straightened arm (hand pushed along the forearm) must fail the 80-100 range."""
    m = {n: v.copy() for n, v in keys[0].items()}
    m["rightHand"][:3, 3] = pos(m, "rightLowerArm") + 0.25 * (pos(m, "rightLowerArm") - pos(m, "rightUpperArm")) / 0.2349
    assert not all(80 <= a <= 100 for a in elbow_angles([m], "right"))


def test_arms_swing_opposite_the_legs(keys):
    """The right hand is furthest forward as the left foot lands (t = 0.5), and the hands stay off the midline."""
    fwd = [-pos(m, "rightHand")[2] for m in keys[:-1]]
    assert int(np.argmax(fwd)) == RUN_FRAMES // 2
    assert all(pos(m, "rightHand")[0] > 0.08 and pos(m, "leftHand")[0] < -0.08 for m in keys)


def rest_rotation(g, name):
    """World rotation of a node in the rest pose (no clip)."""
    parent = {c: i for i, n in enumerate(g.nodes) for c in (n.children or [])}
    i, r = nodes_by_name(g)[name], np.eye(3)
    while i is not None:
        r = _rotation_matrix(g.nodes[i].rotation or [0, 0, 0, 1]) @ r
        i = parent.get(i)
    return r


def test_palms_face_in_thumbs_up_forward(avatar, keys):
    """At rest the palm faces the thigh (-X for the right hand) and the thumb points forward; running, the palm still
    faces the body and the thumb points up/ahead (glTF forward is -Z, up is +Y)."""
    up_fwd = np.array([0, 1, -1]) / math.sqrt(2)
    for side, inward in (("right", -1), ("left", 1)):
        hang = np.array([-inward * 0.17, -1, 0]) / math.hypot(0.17, 1)  # avatar.ARM_HANG in glTF axes
        thumb_rest = hang + [0, 0, -0.8]
        to_key = lambda m: m[side + "Hand"][:3, :3] @ np.linalg.inv(rest_rotation(avatar, side + "Hand"))
        for k, m in enumerate(keys):
            palm, thumb = to_key(m) @ [inward, 0, 0], to_key(m) @ (thumb_rest / np.linalg.norm(thumb_rest))
            assert palm[0] * inward > 0.8, (side, k, palm)
            assert thumb @ up_fwd > 0.5, (side, k, thumb)


def test_hands_in_loose_fists(avatar):
    """Each finger joint bends 70-90 deg (loose, not the clenched teleop fist) and the thumb turns in, on every key."""
    curl = lambda child, parent, k: angle(*(world_matrices(avatar, "run", k)[b][:3, 1] for b in (child, parent)))
    for k in (0, RUN_FRAMES // 2):
        for side in ("left", "right"):
            for f in ("Index", "Middle", "Ring", "Little"):
                assert 70 <= curl(side + f + "Proximal", side + "Hand", k) <= 90, f
                assert 70 <= curl(side + f + "Intermediate", side + f + "Proximal", k) <= 90, f
            assert curl(side + "ThumbProximal", side + "Hand", k) > 30
    for side in ("left", "right"):  # held the same through the cycle
        q = channel_keys(avatar, "run", side + "IndexProximal")
        assert np.ptp(q, axis=0).max() < 1e-6


@pytest.mark.parametrize("name", OTHER_CLIPS)
def test_other_clips_unchanged(avatar, name):
    a, h = clip(avatar, name), hashlib.sha256()
    for c in sorted(a.channels, key=lambda c: (avatar.nodes[c.target.node].name, c.target.path)):
        s = a.samplers[c.sampler]
        h.update(avatar.nodes[c.target.node].name.encode() + c.target.path.encode()
                 + read(avatar, s.input).tobytes() + read(avatar, s.output).tobytes())
    assert h.hexdigest()[:16] == OTHER_CLIPS[name]


@pytest.fixture(scope="module")
def pelvis(avatar):
    """The trousers round the hips and upper thighs, as the mesh actually is: Outfit vertices from 15 cm below the
    hip joints to 10 cm above them, inside the hips' width (the hanging sleeves are further out) in the rest pose."""
    pos = skinned_meshes(avatar)["Outfit"][0]
    hip = rest_and_clip_matrices(avatar)["hips"][1, 3]
    return (pos[:, 1] > hip - 0.15) & (pos[:, 1] < hip + 0.10) & (np.abs(pos[:, 0]) < 0.2)


def fist_vertices_in_pelvis(avatar, pelvis, m, side, inward_shift=0.0):
    """How many skin vertices of one hand (largest weight on its hand, finger or thumb bones), skinned at the key's
    pose `m` and moved `inward_shift` toward the midline, are inside the convex hull of the posed hip region."""
    pos, joints, weights, skin = skinned_meshes(avatar)["Body"]
    names = [avatar.nodes[j].name for j in avatar.skins[skin].joints]
    hand_bones = [i for i, b in enumerate(names) if b == side + "Hand" or b.startswith(side) and
                  any(f in b for f in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    on_hand = np.isin(joints[np.arange(len(joints)), weights.argmax(1)], hand_bones)
    pts = skin_vertices(avatar, "Body", mats=m)[on_hand]
    pts[:, 0] += inward_shift if side == "left" else -inward_shift
    hull = Delaunay(skin_vertices(avatar, "Outfit", mats=m)[pelvis])
    return int((hull.find_simplex(pts) >= 0).sum())


def test_fists_pass_outside_the_hips(avatar, pelvis, keys):
    for side in ("left", "right"):
        assert max(fist_vertices_in_pelvis(avatar, pelvis, m, side) for m in keys) == 0, side


def test_clearance_check_catches_a_fist_in_the_hip(avatar, pelvis, keys):
    """Test of the test: the same fists moved 6 cm toward the midline must be caught."""
    assert max(fist_vertices_in_pelvis(avatar, pelvis, m, "right", 0.06) for m in keys) > 0
