"""Step 1 of the head fit: the selfie video -> SDR frames, MediaPipe face landmarks + blendshapes + segmentation, and
the chosen neutral frames.

Run (plain Python, the dayinlife env: needs mediapipe + opencv):
    python blender/head_frames.py <selfie.mov> <work dir>

The iPhone records 10-bit HLG (BT.2020); ffmpeg here has no zscale/tonemap-to-SDR, so the frames are decoded to 16-bit
R'G'B' and converted to sRGB in numpy (HLG inverse OETF, the BT.2100 OOTF with gamma 1.2, HLG reference white (75%
signal) -> SDR 1.0, BT.2020 -> BT.709 primaries, a soft knee above 0.8). The raw frames stay in <work dir> (they are
not committed); only the small derived data goes to assets_src/head/:
    <work>/frames/fNNN.jpg           every frame, sRGB, portrait 1080x1920
    <work>/mediapipe.npz             per frame: 478 landmarks (px, MediaPipe's relative z), 52 blendshapes, the
                                     4x4 facial transformation matrix, Laplacian sharpness of the face box
    assets_src/head/frames.json      the chosen frames (index, role, yaw/pitch from MediaPipe's matrix)
    <work>/seg/fNNN.png              hair / face-skin / other masks of the chosen frames (selfie multiclass segmenter)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "assets_src" / "head"
W, H = 1080, 1920  # the video's display size (stored 1920x1080, rotated -90 degrees)
MODELS = {"landmarker": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          "segmenter": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"}


# ---------------------------------------------------------------- HLG (BT.2100) -> sRGB
def hlg_to_srgb(rgb16):
    """(h, w, 3) uint16 HLG R'G'B' (BT.2020, full range) -> (h, w, 3) uint8 sRGB."""
    e = rgb16.astype(np.float32) / 65535
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    lin = np.where(e <= 0.5, e * e / 3, (np.exp((e - c) / a) + b) / 12)       # scene linear, [0, 1]
    ys = lin @ np.array([0.2627, 0.6780, 0.0593], np.float32)                 # BT.2020 luminance
    disp = lin * np.maximum(ys, 1e-6)[..., None] ** 0.2                        # OOTF, gamma 1.2
    disp /= 0.2647 ** 1.2                                                      # reference white (75% HLG) -> 1
    to709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32)
    x = np.clip(disp @ to709.T, 0, None)
    x = np.where(x < 0.8, x, 0.8 + 0.2 * (1 - np.exp(-(x - 0.8) / 0.2)))       # soft knee for the bright walls
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8)


def decode(video, frames_dir):
    """Every frame of the video, as sRGB JPEGs (quality 95)."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-vf",
           "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc,format=rgb48le", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n, size = 0, W * H * 3 * 2
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        rgb = hlg_to_srgb(np.frombuffer(buf, np.uint16).reshape(H, W, 3))
        cv2.imwrite(str(frames_dir / f"f{n:03d}.jpg"), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    proc.wait()
    return n


# ---------------------------------------------------------------- MediaPipe
def model(work, key):
    path = work / "models" / Path(MODELS[key]).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSLo", str(path), MODELS[key]], check=True)
    return str(path)


def yaw_pitch(m):
    """Head yaw (deg, + = turned to the camera's right = his left) and pitch (deg, + = chin down) from MediaPipe's
    facial transformation matrix (canonical face -> camera, camera looks down -z, y up)."""
    r = np.asarray(m)[:3, :3]
    fwd = r @ [0, 0, 1.0]  # the face's forward axis in camera coordinates (toward the camera when frontal)
    return np.degrees(np.arctan2(fwd[0], fwd[2])), np.degrees(np.arctan2(-fwd[1], fwd[2]))


def landmark_all(frames_dir, n, work):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model(work, "landmarker")),
                                        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    lm, bs, mats, sharp, names = np.full((n, 478, 3), np.nan), np.full((n, 52), np.nan), np.full((n, 4, 4), np.nan), np.zeros(n), None
    with vision.FaceLandmarker.create_from_options(opts) as det:
        for i in range(n):
            bgr = cv2.imread(str(frames_dir / f"f{i:03d}.jpg"))
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[..., ::-1])))
            if not res.face_landmarks:
                continue
            lm[i] = [(p.x * W, p.y * H, p.z * W) for p in res.face_landmarks[0]]
            bs[i] = [c.score for c in res.face_blendshapes[0]]
            names = [c.category_name for c in res.face_blendshapes[0]]
            mats[i] = np.asarray(res.facial_transformation_matrixes[0])
            x0, y0 = np.maximum(lm[i, :, :2].min(0).astype(int), 0)
            x1, y1 = lm[i, :, :2].max(0).astype(int)
            sharp[i] = cv2.Laplacian(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return lm, bs, mats, sharp, names


def segment(frames_dir, idx, work):
    """Per chosen frame: an 8-bit mask image, R = hair, G = face skin, B = body skin (confidences x 255)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    (work / "seg").mkdir(exist_ok=True)
    opts = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=model(work, "segmenter")),
                                        output_confidence_masks=True)
    with vision.ImageSegmenter.create_from_options(opts) as seg:
        for i in idx:
            bgr = cv2.imread(str(frames_dir / f"f{i:03d}.jpg"))
            res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[..., ::-1])))
            conf = [m.numpy_view()[..., 0] for m in res.confidence_masks]  # background, hair, body-skin, face-skin, clothes, others
            out = np.stack([conf[2], conf[3], conf[1]], -1)  # BGR order on disk: B body-skin, G face-skin, R hair
            cv2.imwrite(str(work / "seg" / f"f{i:03d}.png"), np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- choosing the frames
ROLES = {  # role: (target yaw, target pitch) in degrees; neutral expression only. The video starts mid-turn at
    # yaw +20 (he only turns further right while smiling), so that is the right-hand three-quarter view.
    "front": (0, -3), "left34": (-30, -5), "right34": (20, -10), "down": (0, 20),
}


def choose(bs, names, mats, sharp, per_role=3):
    """For each role the `per_role` sharpest neutral frames nearest the role's pose. Neutral = no smile, jaw closed,
    eyes open (MediaPipe blendshapes)."""
    k = {n: i for i, n in enumerate(names)}
    smile = bs[:, k["mouthSmileLeft"]] + bs[:, k["mouthSmileRight"]]
    neutral = (smile < 0.25) & (bs[:, k["jawOpen"]] < 0.12) & (bs[:, k["eyeBlinkLeft"]] < 0.5) & (bs[:, k["eyeBlinkRight"]] < 0.5)
    yp = np.array([yaw_pitch(m) if np.isfinite(m).all() else (np.nan, np.nan) for m in mats])
    chosen = []
    for role, (yaw, pitch) in ROLES.items():
        dist = np.hypot(yp[:, 0] - yaw, yp[:, 1] - pitch)
        ok = neutral & (dist < 8) & np.isfinite(dist)
        cand = np.flatnonzero(ok)
        cand = cand[np.argsort(-(sharp[cand] / sharp[cand].max() - dist[cand] / 8))] if len(cand) else cand
        picked = []
        for i in cand:  # spread them out in time a little (>= 3 frames apart)
            if all(abs(int(i) - j) >= 3 for j in picked):
                picked.append(int(i))
            if len(picked) == per_role:
                break
        for rank, i in enumerate(picked):
            chosen.append({"frame": i, "role": role, "rank": rank, "yaw": round(float(yp[i, 0]), 1),
                           "pitch": round(float(yp[i, 1]), 1), "smile": round(float(smile[i]), 3),
                           "jaw": round(float(bs[i, k["jawOpen"]]), 3), "sharpness": round(float(sharp[i]), 1)})
    return chosen, yp, neutral


def main(video, work):
    work = Path(work)
    frames = work / "frames"
    n = len(list(frames.glob("f*.jpg"))) if frames.exists() else 0
    if n == 0:
        n = decode(video, frames)
    print(f"{n} frames in {frames}")
    cache = work / "mediapipe.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        lm, bs, mats, sharp, names = z["landmarks"], z["blendshapes"], z["matrices"], z["sharpness"], list(z["names"])
    else:
        lm, bs, mats, sharp, names = landmark_all(frames, n, work)
        np.savez_compressed(cache, landmarks=lm, blendshapes=bs, matrices=mats, sharpness=sharp, names=np.array(names))
    chosen, yp, neutral = choose(bs, names, mats, sharp)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames.json").write_text(json.dumps({"video": Path(video).name, "size": [W, H], "chosen": chosen}, indent=1))
    segment(frames, sorted({c["frame"] for c in chosen}), work)
    print(" frame  yaw  pitch neutral")
    for i in range(0, n, 6):
        print(f"  {i:3d} {yp[i, 0]:6.1f} {yp[i, 1]:6.1f}  {bool(neutral[i])}")
    for c in chosen:
        print(c)


if __name__ == "__main__":
    main(*sys.argv[1:3])
