"""Transcribe the "On My Way" passage of Krishna's lobby video into the key presses the piano cell replays
(web/assets/piano_notes.json), and cut the passage's audio (web/assets/on_my_way.mp3).

  python tools/export_piano_notes.py [RAW_NPZ] [VIDEO]

RAW_NPZ: the raw outputs of the ByteDance piano transcription model (piano_transcription_inference, Kong et al.
2021) at 100 frames/s: reg_onset_output, reg_offset_output, frame_output, velocity_output (frames x 88 keys, key 0 =
MIDI 21), reg_pedal_offset_output, pedal_frame_output (frames x 1). Default: robot_source/piano/transcription_passage.npz
(the passage +-2 s, from frame0).
VIDEO: the phone video (156 s, AAC 48 kHz stereo), only needed to re-cut the audio. The passage is START to
START + DURATION (one ride lap).
Bass attacks (below A2) with no sounding pitch in the next BASS_SUSTAIN frames are dropped as rumble.

The notes follow the library's own post-processing (piano_transcription_inference/utilities.py and piano_vad.py)
with one change: its onset threshold (0.3) finds ~1.2 notes/s here, because the phone mic and the reverberant
lobby smear the attacks. For MIDI >= BASS_BELOW the onset peaks are real down to ONSET_THRESHOLD (about 90% of
them are in B minor, against 58% by chance); below it the weak peaks are mostly room rumble, so the bass keeps
the library's 0.3.
  onset    a local maximum of reg_onset_output above the key's threshold, monotonic over 2 frames on each side,
           refined to a fraction of a frame from its neighbours (paper section III-D)
  offset   the library's rule: the first frame where frame_output drops to FRAME_THRESHOLD, or an offset peak
           (reg_offset_output > OFFSET_THRESHOLD, monotonic over 4 frames) before it if that peak is nearer
           the drop than the onset; the same key's next onset ends the note earlier (whole frames: the
           library's sub-frame offset shift, < 5 ms, is left out)
  velocity velocity_output at the onset frame x 128 (MIDI velocity, as the library writes it), 1..127
Then for the page: onsets of one key closer than MERGE are one note; a key is held at least MIN_DUR (a 10 ms
press would not show) and at most MAX_DUR (under the pedal the strings ring on after the finger lifts, so the
frame model's length overstates the press), and is released REPRESS_GAP before that key's next onset.

Output (times in s from the passage start, 3 decimals):
  notes  [[t_on, t_off, midi, velocity], ...] sorted by t_on, then midi
  hands  per note "L" or "R": left hand below SPLIT (middle C), right hand from it. A split anywhere from F#3
         to E4 leaves the same 5 chords no hand could span (all octave doublings the model hears, e.g. B1 B2 B3
         together), so a moving split would gain nothing here; middle C gives 51 L / 59 R.
  pedal  [[t_on, t_off], ...] sustain pedal, the library's rule on pedal_frame_output / reg_pedal_offset_output
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_NOTES = ROOT / "web" / "assets" / "piano_notes.json"
OUT_AUDIO = ROOT / "web" / "assets" / "on_my_way.mp3"
START, DURATION = 50.0, 38.8  # s into the video: 0:50.0 to 1:28.8
VIDEO_NAME = "145f31c1-1000011334.mp4"
RAW = Path(__file__).resolve().parent.parent / "robot_source" / "piano" / "transcription_passage.npz"
FPS = 100                     # transcription frames per second
LOWEST = 21                   # MIDI note of key index 0 (A0)
ONSET_THRESHOLD = 0.05        # MIDI >= BASS_BELOW
BASS_ONSET_THRESHOLD = 0.3    # MIDI < BASS_BELOW (the library's default)
BASS_BELOW = 45               # A2
BASS_SUSTAIN = 10             # frames: a bass attack with no sounding pitch (frame_output) this soon after is rumble
FRAME_THRESHOLD = 0.1         # library defaults
OFFSET_THRESHOLD = 0.3
PEDAL_FRAME_THRESHOLD = 0.5
PEDAL_OFFSET_THRESHOLD = 0.2
MERGE = 0.06                  # s
MIN_DUR, MAX_DUR = 0.12, 1.5  # s
REPRESS_GAP = 0.03            # s
SPLIT = 60                    # middle C: lowest note of the right hand
FADE = 0.05                   # s, audio fade in and out so the loop doesn't click


def peaks(x, threshold, neighbour):
    """Frames n where x[n] > threshold and x rises over the `neighbour` frames before n and falls over the ones
    after (the library's get_binarized_output_from_regression), and each one's sub-frame shift."""
    n = np.arange(neighbour, len(x) - neighbour)
    ok = x[n] > threshold
    for i in range(neighbour):
        ok &= (x[n - i] >= x[n - i - 1]) & (x[n + i] >= x[n + i + 1])
    n = n[ok]
    before, at, after = x[n - 1], x[n], x[n + 1]
    shift = np.where(before > after, (after - before) / (at - after), (after - before) / (at - before)) / 2
    return n, shift


def note_end(frame, offset_peaks, b, stop):
    """Frame at which the note with onset frame b ends (the library's rule); stop: the key's next onset."""
    after = np.arange(b + 1, stop)
    drop = after[frame[after] <= FRAME_THRESHOLD]
    if not len(drop):
        return stop - 1
    fd = drop[0]
    oo = offset_peaks[(offset_peaks > b) & (offset_peaks <= fd)]
    return oo[0] if len(oo) and oo[0] - b > fd - oo[0] else fd


def transcribe(raw):
    """[[t_on, t_off, midi, velocity], ...] for the passage, sorted."""
    first, last = round(START * FPS), round((START + DURATION) * FPS)
    notes = []
    for k in range(raw["frame_output"].shape[1]):
        midi = LOWEST + k
        onsets, shift = peaks(raw["reg_onset_output"][:, k], ONSET_THRESHOLD if midi >= BASS_BELOW else BASS_ONSET_THRESHOLD, 2)
        offsets, _ = peaks(raw["reg_offset_output"][:, k], OFFSET_THRESHOLD, 4)
        keep = (onsets >= first) & (onsets < last)
        stops = np.append(onsets[1:], len(raw["frame_output"]))[keep]
        key = []
        for b, s, stop in zip(onsets[keep], shift[keep], stops):
            if midi < BASS_BELOW and raw["frame_output"][b:b + BASS_SUSTAIN, k].max() < FRAME_THRESHOLD:
                continue  # rumble or a sub-octave echo of a real note: an attack with no pitch behind it
            on = (b + s) / FPS - START
            off = note_end(raw["frame_output"][:, k], offsets, b, stop) / FPS - START
            vel = int(np.clip(raw["velocity_output"][b, k] * 128, 1, 127))
            if key and on - key[-1][0] < MERGE:  # the same attack found twice: one note
                key[-1] = [key[-1][0], max(key[-1][1], off), midi, max(key[-1][3], vel)]
            else:
                key.append([on, off, midi, vel])
        for i, (on, off, _, _) in enumerate(key):
            off = on + np.clip(off - on, MIN_DUR, MAX_DUR)
            if i + 1 < len(key):
                off = min(off, key[i + 1][0] - REPRESS_GAP)
            key[i][:2] = [max(on, 0.0), min(off, DURATION)]
        notes += key
    return sorted([[round(on, 3), round(off, 3), m, v] for on, off, m, v in notes], key=lambda n: (n[0], n[2]))


def pedal_spans(raw):
    """[[t_on, t_off], ...] of the sustain pedal in the passage (the library's pedal rule): down where
    pedal_frame_output rises through PEDAL_FRAME_THRESHOLD; up at the next offset peak, or 10 frames after the
    frame output falls back to the threshold if no peak comes first."""
    f = raw["pedal_frame_output"][:, 0]
    up = set(peaks(raw["reg_pedal_offset_output"][:, 0], PEDAL_OFFSET_THRESHOLD, 4)[0].tolist())
    spans, bgn, gone = [], None, None
    for i in range(1, len(f)):
        if bgn is None:
            if f[i] >= PEDAL_FRAME_THRESHOLD and f[i] > f[i - 1]:
                bgn = i
            continue
        if gone is None and f[i] <= PEDAL_FRAME_THRESHOLD:
            gone = i
        if i in up or (gone is not None and i - gone >= 10):
            spans.append((bgn, i if i in up else gone))
            bgn, gone = None, None
    spans = [(max(a / FPS - START, 0.0), min(b / FPS - START, DURATION)) for a, b in spans]
    return [[round(a, 3), round(b, 3)] for a, b in spans if b > a]


def cut_audio(video, out_path=OUT_AUDIO):
    """The passage's audio as MP3 128 kb/s stereo (every browser decodes MP3; open-source Chromium builds lack AAC),
    faded in and out over FADE, no metadata from the video."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    fade = f"afade=t=in:st=0:d={FADE},afade=t=out:st={DURATION - FADE}:d={FADE}"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", str(START), "-t", str(DURATION),
                    "-i", str(video), "-vn", "-map_metadata", "-1", "-ac", "2", "-ar", "48000", "-af", fade,
                    "-c:a", "libmp3lame", "-b:a", "128k", str(out_path)], check=True)


def load_raw(path):
    """The raw outputs as full-video arrays. robot_source keeps only the passage (+-2 s), starting at frame0."""
    raw = dict(np.load(path))
    f0 = int(raw.pop("frame0", 0))
    return {k: np.concatenate([np.zeros((f0,) + v.shape[1:], v.dtype), v]) for k, v in raw.items()}


def main(raw_path=RAW, video=None, out_path=OUT_NOTES):
    raw = load_raw(raw_path)
    notes = transcribe(raw)
    out = {
        "source": f"{VIDEO_NAME} {START:.1f}-{START + DURATION:.1f} s, piano_transcription_inference (Kong et al. "
                  f"2021) onsets > {ONSET_THRESHOLD} (MIDI >= {BASS_BELOW}) / > {BASS_ONSET_THRESHOLD} (below)",
        "start": START, "duration": DURATION,
        "notes": notes,
        "hands": ["L" if m < SPLIT else "R" for _, _, m, _ in notes],
        "pedal": pedal_spans(raw),
    }
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    if video:  # the audio needs the original phone video (not kept in the repo)
        cut_audio(video)
    in_key = np.mean([m % 12 in (11, 1, 2, 4, 6, 7, 9) for _, _, m, _ in notes])
    print(f"{len(notes)} notes ({len(notes) / DURATION:.2f}/s), {in_key:.1%} in B minor, "
          f"{out['hands'].count('L')} L / {out['hands'].count('R')} R, {len(out['pedal'])} pedal spans -> "
          f"{Path(out_path).name}" + (f", {OUT_AUDIO.name}" if video else " (audio not re-cut: no video given)"))


if __name__ == "__main__":
    main(*sys.argv[1:])
