"""check_vs_sim_video.py <export.npz> <replay.html> <video.mp4> <episode> <out dir>: does the reference replay reproduce the sim's
own camera? For a few frames k of the episode's clip in a video_rollout.py --parallel video (clips concatenated in env order,
one frame per step, rendered after the physics and before the reset), render the replay headless (software WebGL) at row k + 1
(the expected alignment) and at row k, and compare the red and green cube silhouettes: centroid error [px] and IoU."""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

src, page, video, ep, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
z = np.load(src, allow_pickle=True)
L, s0 = int(z["ep_len"][ep]), int(z["ep_start"][ep])
clip0 = int(z["ep_len"][:ep].sum())  # the clip's first frame in the concatenated video
red = z["poses"][s0:s0 + L, -2, :3]
speed = np.r_[np.linalg.norm(np.diff(red, axis=0), axis=1), 0.0]
ks = sorted({20, int(np.argmax(speed[:-2])), L - 2})  # arm moving with the cubes still, red's fastest step, the settled stack
prof = os.path.join(out, "chrome_prof")


def render(row, path):
    subprocess.run(["nice", "-n", "19", "google-chrome", "--headless=new", "--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                    "--no-first-run", f"--user-data-dir={prof}", "--hide-scrollbars", "--window-size=1280,1200", "--virtual-time-budget=15000",
                    f"--screenshot={path}", f"file://{os.path.abspath(page)}?ep={ep}&k={row}&still=1280x960"], check=True, capture_output=True)
    img = Image.open(path).convert("RGB").crop((0, 0, 1280, 960))
    img.save(path)
    return np.asarray(img).astype(int)


def frame(k, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vf", f"select=eq(n\\,{clip0 + k})", "-vframes", "1", path], check=True)
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


# by hue dominance: the sim camera renders the cubes much less saturated than the replay (red - max(g, b) 116 vs 216)
masks = {"red": lambda a: a[..., 0] - np.maximum(a[..., 1], a[..., 2]) > 60,
         "green": lambda a: a[..., 1] - np.maximum(a[..., 0], a[..., 2]) > 60}


def compare(a, b, name):
    ma, mb = masks[name](a), masks[name](b)
    if not ma.any() or not mb.any():
        return float("nan"), float("nan"), int(ma.sum()), int(mb.sum())
    ca, cb = np.argwhere(ma).mean(0), np.argwhere(mb).mean(0)
    return float(np.linalg.norm(ca - cb)), float((ma & mb).sum() / (ma | mb).sum()), int(ma.sum()), int(mb.sum())


print(f"episode {ep}: {L} rows, clip starts at video frame {clip0}; red speed at the chosen rows (mm/step): "
      + ", ".join(f"k {k}: {1000 * speed[k]:.1f}" for k in ks))
print(f"{'frame k':>8} {'replay row':>10} {'cube':>6} {'centroid err px':>16} {'IoU':>6} {'px video':>9} {'px replay':>10}")
panels = []
for k in ks:
    v = frame(k, os.path.join(out, f"video_k{k}.png"))
    for row in (k + 1, k):
        r = render(row, os.path.join(out, f"replay_row{row}.png"))
        for name in ("red", "green"):
            d, iou, nv, nr = compare(v, r, name)
            print(f"{k:>8} {row:>10} {name:>6} {d:>16.2f} {iou:>6.3f} {nv:>9} {nr:>10}")
        if row == k + 1:
            panels.append(np.concatenate([v, r, (v + r) // 2], axis=1))
Image.fromarray(np.concatenate(panels, axis=0).astype(np.uint8)).resize((1920, 480 * len(panels))).save(os.path.join(out, "check_vs_sim_video.png"))
print("wrote", os.path.join(out, "check_vs_sim_video.png"), "(columns: sim video frame k | replay row k + 1 | 50 % blend)")
