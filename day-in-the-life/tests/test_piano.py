"""The piano cell: the model (blender/scene_piano.py -> piano.glb), checked against a real piano's keyboard, and
the replay (tools/export_piano_notes.py -> piano_notes.json and on_my_way.mp3).
Build first:  blender -b --factory-startup -P blender/scene_piano.py   and
              python tools/export_piano_notes.py RAW_NPZ VIDEO   (see its docstring)
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gltf_utils import ASSETS, load, nodes_by_name

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import export_piano_notes as exporter  # noqa: E402

# A real piano: 88 keys A0 (MIDI 21) .. C8 (108), 52 white ones 23.5 mm apart, white keys ~150 mm long, black ones
# shorter and raised; the white key tops 0.72 m above the floor.
MIDI = range(21, 109)
BLACK_PCS = {1, 3, 6, 8, 10}
WHITE_PITCH, WHITE_LEN, BLACK_LEN, BLACK_RISE, KEY_TOP = 0.0235, 0.150, 0.095, 0.0125, 0.72
DIP = 0.010  # a pressed key's front goes down ~10 mm
B_MINOR = {11, 1, 2, 4, 6, 7, 9}  # B C# D E F# G A
PAGE_NODES = {"keys", "bench", "seat", "hand_L_home", "hand_R_home", "pedal_sustain"} | {f"key_{m}" for m in MIDI}


@pytest.fixture(scope="module")
def glb():
    return load("piano")


@pytest.fixture(scope="module")
def notes():
    return json.loads((ASSETS / "piano_notes.json").read_text())


def node(g, name):
    return g.nodes[nodes_by_name(g)[name]]


def world(g, name):
    """World position of a node: the sum of the translations up its parents (no node has a rotation or scale)."""
    parent = {c: i for i, n in enumerate(g.nodes) for c in (n.children or [])}
    i, p = nodes_by_name(g)[name], np.zeros(3)
    while i is not None:
        p += g.nodes[i].translation or [0, 0, 0]
        i = parent.get(i)
    return p


def bounds(g, name):
    """Min and max corner of a node's mesh in its own frame."""
    acc = [g.accessors[p.attributes.POSITION] for p in g.meshes[node(g, name).mesh].primitives]
    return np.min([a.min for a in acc], 0), np.max([a.max for a in acc], 0)


def vertices(g, name):
    blob, out = g.binary_blob(), []
    for prim in g.meshes[node(g, name).mesh].primitives:
        a = g.accessors[prim.attributes.POSITION]
        v = g.bufferViews[a.bufferView]
        out.append(np.frombuffer(blob[v.byteOffset + (a.byteOffset or 0):][: a.count * 12], np.float32).reshape(-1, 3))
    return np.concatenate(out)


def materials(g, name):
    return [g.materials[p.material] for p in g.meshes[node(g, name).mesh].primitives]


# ---- the model ----------------------------------------------------------------------------------------------

def test_key_nodes(glb):
    """88 nodes key_21 .. key_108, all the children of `keys` (a root node), each with its own mesh."""
    names = nodes_by_name(glb)
    keys = node(glb, "keys")
    assert names["keys"] in glb.scenes[0].nodes and keys.mesh is None
    assert sorted(glb.nodes[c].name for c in keys.children) == sorted(f"key_{m}" for m in MIDI)
    assert all(glb.nodes[names[f"key_{m}"]].mesh is not None for m in MIDI)
    assert len([n for n in glb.nodes if n.name.startswith("key_")]) == 88


def test_no_stray_transforms(glb):
    """No node is rotated or scaled (the page rotates keys and the sustain pedal from zero); only the nodes the page
    places things by carry a translation; the rest of the piano is one static mesh at the identity."""
    for n in glb.nodes:
        assert n.rotation is None and n.scale is None and n.matrix is None, n.name
        assert n.translation is None or n.name in PAGE_NODES, n.name
    assert {glb.nodes[i].name for i in glb.scenes[0].nodes} == PAGE_NODES - {f"key_{m}" for m in MIDI} | {"piano"}
    assert node(glb, "keys").translation == pytest.approx([0, KEY_TOP, 0], abs=1e-6)


def test_white_black_pattern(glb):
    """The colours follow the piano's pattern (C# D# F# G# A# black), 52 white and 36 black, A0 and C8 white."""
    black = {m: materials(glb, f"key_{m}")[0].name == "ebony" for m in MIDI}
    for m in MIDI:
        assert black[m] == (m % 12 in BLACK_PCS), m
        assert materials(glb, f"key_{m}")[0].name == ("ebony" if black[m] else "ivory")
    assert sum(black.values()) == 36 and not black[21] and not black[108]
    pattern = "".join("b" if black[m] else "w" for m in range(24, 36))  # C1 .. B1
    assert pattern == "wbwbwwbwbwbw"


def test_key_positions(glb):
    """x increases with the note; the white keys are WHITE_PITCH apart and centred on x = 0 (1.222 m in all);
    each black key lies between its neighbours, at a real piano's place: C-E and F-B each split their back evenly
    between their white and black keys."""
    x = {m: world(glb, f"key_{m}")[0] for m in MIDI}
    assert all(x[m + 1] > x[m] for m in MIDI[:-1])
    whites = [m for m in MIDI if m % 12 not in BLACK_PCS]
    assert np.abs(np.diff([x[m] for m in whites]) - WHITE_PITCH).max() < 1e-6
    lo, hi = x[21] + bounds(glb, "key_21")[0][0], x[108] + bounds(glb, "key_108")[1][0]
    assert abs(lo + hi) < 1e-6 and abs(hi - lo - (52 * WHITE_PITCH - 0.001)) < 1e-5  # half a 1 mm gap at each end
    for m in MIDI:
        if m % 12 in BLACK_PCS:
            assert x[m - 1] < x[m] < x[m + 1]
            group = m - m % 12 if m % 12 < 5 else m - m % 12 + 5  # its group's C or F
            left = x[group] - WHITE_PITCH / 2 if group >= 21 else x[21] - 2.5 * WHITE_PITCH  # A#0: F0 would be 2 below A0
            slots = 5 if m % 12 < 5 else 7
            k = {1: 1.5, 3: 3.5, 6: 1.5, 8: 3.5, 10: 5.5}[m % 12]
            assert abs(x[m] - left - k * (3 if slots == 5 else 4) * WHITE_PITCH / slots) < 1e-6, m


def test_keyboard_height_and_pivots(glb):
    """Each key node is at its key's back end, on its top surface: the mesh runs from z = 0 (back) to its length
    (front, the player's side) and from its top (y = 0) down. White tops are KEY_TOP above the floor and their
    fronts at z = 0 (the origin's edge); black tops BLACK_RISE higher, BLACK_LEN long; black and white keys reach
    down to the same depth (no gap under the black keys)."""
    bottoms = set()
    for m in MIDI:
        black = m % 12 in BLACK_PCS
        (x0, y0, z0), (x1, y1, z1) = bounds(glb, f"key_{m}")
        p = world(glb, f"key_{m}")
        assert abs(y1) < 1e-6 and abs(z0) < 1e-6, m
        assert abs(z1 - (BLACK_LEN if black else WHITE_LEN)) < 1e-6, m
        assert abs(p[1] - KEY_TOP - (BLACK_RISE if black else 0)) < 1e-6, m
        assert abs(p[2] + WHITE_LEN) < 1e-6, m  # every back end on one line under the fallboard
        bottoms.add(round(p[1] + y0, 5))
        if not black:
            assert abs(x1 - x0 - (WHITE_PITCH - 0.001)) < 1e-5, m  # full width at the front
    assert len(bottoms) == 1


def test_press_dips_the_front(glb):
    """A + rotation about x of asin(DIP / length) lowers the front of the key's top by DIP and does not lift
    any of it above the rest position (the pivot is the top back edge)."""
    for m, length in ((60, WHITE_LEN), (61, BLACK_LEN)):
        v = vertices(glb, f"key_{m}")
        a = math.asin(DIP / length)
        rot = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        pressed = v @ rot.T
        top_front = (np.abs(v[:, 1]) < 1e-6) & (v[:, 2] > v[:, 2].max() - 0.0045)
        assert top_front.any() and np.abs(pressed[top_front, 1] + DIP * v[top_front, 2] / length).max() < 1e-4
        assert pressed[:, 1].max() < 1e-6


def test_frame_and_proportions(glb):
    """The floor is y = 0 (the casters stand on it); the body is behind the keyboard (-z) and 1.48 m wide, 1.55 m
    long; the player's stool is in front (+z) with its seat at the bench's top centre."""
    lo, hi = bounds(glb, "piano")
    assert abs(lo[1]) < 1e-4
    assert abs(lo[2] + 1.53) < 0.005 and abs(hi[2] - 0.02) < 1e-3
    case = vertices(glb, "piano")
    below_lid = case[case[:, 1] < 0.98]
    assert np.abs(below_lid[:, 0]).max() == pytest.approx(0.74, abs=1e-3)
    bench, seat = world(glb, "bench"), world(glb, "seat")
    assert node(glb, "seat").mesh is None and seat[2] > 0.3 and abs(bench[1]) < 1e-6
    assert seat[[0, 2]] == pytest.approx(bench[[0, 2]], abs=1e-6)
    assert seat[1] == pytest.approx(bench[1] + bounds(glb, "bench")[1][1], abs=1e-4)
    assert 0.45 < seat[1] < 0.55
    assert bench[1] + bounds(glb, "bench")[0][1] > -0.003  # the splayed legs' tilted ends, at most 3 mm into the floor


def test_hand_homes(glb):
    """Empties on the key tops of C3 and C5 (an octave below and above middle C), on the key."""
    for name, m in (("hand_L_home", 48), ("hand_R_home", 72)):
        h, k = world(glb, name), world(glb, f"key_{m}")
        assert node(glb, name).mesh is None
        assert h[0] == pytest.approx(k[0], abs=1e-6) and h[1] == pytest.approx(KEY_TOP, abs=1e-6)
        assert -WHITE_LEN < h[2] < 0


def test_materials(glb):
    """Black gloss lacquer with a clear coat for the case, ivory and ebony keys, all physically based."""
    mats = {m.name: m for m in glb.materials}
    lac = mats["lacquer"]
    assert max(lac.pbrMetallicRoughness.baseColorFactor[:3]) < 0.01 and lac.pbrMetallicRoughness.metallicFactor == 0
    assert lac.extensions["KHR_materials_clearcoat"]["clearcoatFactor"] == 1
    assert min(mats["ivory"].pbrMetallicRoughness.baseColorFactor[:3]) > 0.6
    assert max(mats["ebony"].pbrMetallicRoughness.baseColorFactor[:3]) < 0.02
    assert "lacquer" in [m.name for m in materials(glb, "piano")]


# ---- the transcription rules (synthetic inputs) ---------------------------------------------------------------

def test_peaks_rule():
    """Onsets: above the threshold and monotonic over `neighbour` frames each side; the shift is the paper's
    sub-frame estimate from the two neighbours."""
    x = np.zeros(30)
    x[3:8] = [0.1, 0.3, 0.5, 0.4, 0.2]   # a peak at 5
    x[12:17] = [0.1, 0.4, 0.3, 0.45, 0.1]  # not monotonic before 15: no peak at 13 or 15 with neighbour 2
    x[20:25] = [0.01, 0.02, 0.04, 0.02, 0.01]  # below the threshold
    n, shift = exporter.peaks(x, 0.05, 2)
    assert n.tolist() == [5] and shift[0] == pytest.approx((0.4 - 0.3) / (0.5 - 0.3) / 2)
    assert exporter.peaks(x, 0.03, 2)[0].tolist() == [5, 22]


def test_note_end_rule():
    """The library's offset rule: where frame_output drops to FRAME_THRESHOLD, or an earlier offset peak nearer the
    drop than the onset; the key's next onset cuts the note the frame before."""
    frame = np.full(100, 0.9)
    frame[30:] = 0.05
    assert exporter.note_end(frame, np.array([], int), 10, 100) == 30
    assert exporter.note_end(frame, np.array([25]), 10, 100) == 25  # 15 frames after the onset, 5 before the drop
    assert exporter.note_end(frame, np.array([12]), 10, 100) == 30  # nearer the onset: ignored
    assert exporter.note_end(frame, np.array([], int), 10, 20) == 19


def test_transcribe_rules(monkeypatch):
    """On a made-up recording: per-key thresholds, duplicate onsets merged, durations clamped, a key released
    before it is struck again, velocity x 128."""
    monkeypatch.setattr(exporter, "START", 1.0)
    monkeypatch.setattr(exporter, "DURATION", 4.0)
    frames = 600
    raw = {k: np.zeros((frames, 88), np.float32) for k in ("reg_onset_output", "reg_offset_output", "frame_output")}
    raw["velocity_output"] = np.full((frames, 88), 0.5, np.float32)
    bump = np.array([0.2, 0.5, 1.0, 0.5, 0.2])  # an onset peak of height 1, two frames either side
    onsets = [(60, 150, 0.1),                    # weak, MIDI 60: kept
              (30, 150, 0.1),                    # as weak in the bass: dropped
              (64, 200, 0.5), (64, 205, 0.4),    # one attack seen twice, 50 ms apart
              (67, 300, 0.5), (67, 310, 0.5),    # struck again 100 ms later
              (72, 50, 0.9)]                     # before the passage: dropped
    for midi, f, height in onsets:
        col = raw["reg_onset_output"][f - 2:f + 3, midi - 21]
        col[:] = np.maximum(col, bump * height)
    raw["frame_output"][200:420, 64 - 21] = 0.9  # sounds 2.2 s: clamped to MAX_DUR
    raw["frame_output"][300:400, 67 - 21] = 0.9
    notes = exporter.transcribe(raw)
    assert [n[2] for n in notes] == [60, 64, 67, 67]
    assert notes[0][:2] == pytest.approx([0.5, 0.5 + exporter.MIN_DUR], abs=1e-3)  # never sounds: MIN_DUR
    assert notes[1][:2] == pytest.approx([1.0, 1.0 + exporter.MAX_DUR], abs=1e-3)
    assert notes[2][1] == pytest.approx(notes[3][0] - exporter.REPRESS_GAP, abs=1e-3)
    assert all(n[3] == 64 for n in notes)


# ---- the replay files ---------------------------------------------------------------------------------------

def test_notes_file(notes):
    """Schema, order, ranges; the same key is never held twice at once; hands split at middle C."""
    assert notes["start"] == 50.0 and notes["duration"] == 38.8 and notes["source"]
    n = np.array(notes["notes"], float)
    assert n.shape[1] == 4 and len(n) == len(notes["hands"])
    order = sorted(range(len(n)), key=lambda i: (n[i, 0], n[i, 2]))
    assert order == list(range(len(n)))
    assert (n[:, 0] >= 0).all() and (n[:, 1] <= 38.8).all() and (n[:, 1] > n[:, 0]).all()
    assert (n[:, 1] - n[:, 0]).max() <= exporter.MAX_DUR + 1e-3
    assert all(isinstance(v, int) for row in notes["notes"] for v in row[2:])
    assert n[:, 2].min() >= 21 and n[:, 2].max() <= 108 and n[:, 3].min() >= 1 and n[:, 3].max() <= 127
    for m in np.unique(n[:, 2]):
        k = n[n[:, 2] == m]
        assert (k[1:, 0] - k[:-1, 1] >= exporter.REPRESS_GAP - 1e-3).all(), m
    assert notes["hands"] == ["L" if m < 60 else "R" for m in n[:, 2]]
    p = np.array(notes["pedal"])
    assert len(p) and (p[:, 1] > p[:, 0]).all() and (p[1:, 0] >= p[:-1, 1]).all()
    assert p.min() >= 0 and p.max() <= 38.8


def test_notes_are_the_playing(notes):
    """Mostly in Krishna's key (B minor: 7 of the 12 pitch classes, 58% by chance), and denser than the library's
    default threshold finds (~1.2 notes/s)."""
    m = np.array([row[2] for row in notes["notes"]])
    in_key = np.isin(m % 12, list(B_MINOR)).mean()
    rate = len(m) / notes["duration"]
    print(f"\n{len(m)} notes, {rate:.2f} notes/s, {in_key:.1%} in B minor")
    assert in_key >= 0.85 and rate > 2.0


def ffmpeg_tool(name):
    path = shutil.which(name) or f"/opt/homebrew/bin/{name}"
    if not Path(path).exists():
        pytest.skip(f"{name} not found")
    return path


def test_audio():
    """The passage: 38.8 s of MP3 stereo at 48 kHz, ~128 kb/s, faded in and out (the first and last 2 ms are
    far quieter than what follows / precedes them)."""
    path = ASSETS / "on_my_way.mp3"
    info = json.loads(subprocess.run([ffmpeg_tool("ffprobe"), "-v", "error", "-show_entries",
                                      "format=duration:stream=codec_name,channels,sample_rate,bit_rate", "-of", "json", str(path)],
                                     capture_output=True, text=True, check=True).stdout)
    (stream,) = info["streams"]
    assert abs(float(info["format"]["duration"]) - 38.8) <= 0.05
    assert stream["codec_name"] == "mp3" and stream["channels"] == 2 and stream["sample_rate"] == "48000"
    assert 110e3 < int(stream["bit_rate"]) < 145e3
    pcm = subprocess.run([ffmpeg_tool("ffmpeg"), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(pcm, np.float32)
    assert abs(len(y) / 48000 - 38.8) <= 0.05
    rms = lambda a: np.sqrt(np.mean(a.astype(np.float64) ** 2))  # noqa: E731
    ms = 48
    assert rms(y[:2 * ms]) < 0.2 * rms(y[100 * ms:300 * ms])
    assert rms(y[-2 * ms:]) < 0.2 * rms(y[-300 * ms:-100 * ms])
