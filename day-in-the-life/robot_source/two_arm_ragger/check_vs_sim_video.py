"""check_vs_sim_video.py <export.npz> <replay.html> <frames_dir> <episode> <out_dir> [row ...]: does the reference replay reproduce the
sim's own camera? The sim camera image k was written in the same logger call as raw record k (after the step's physics), so kept row r
pairs with frames_dir/<raw_index[r]>.png. For a few rows of the episode, render the replay headless (software WebGL) at row r and at r ± 3,
and compare silhouettes, by hue, of the orange arm links (the KUKA links' URDF colour) and of the object and goal (red and blue faces): centroid error
[px] and IoU. Also writes sim | replay | 50 % blend strips."""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

src, page, frames, ep, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
z = np.load(src, allow_pickle=True)
s0, L = int(z["ep_start"][ep]), int(z["ep_len"][ep])
rows = [int(a) for a in sys.argv[6:]] or [30, L // 2, L - 1]
os.makedirs(out, exist_ok=True)
prof = os.path.join(out, "chrome_prof")
assert f'"index": {ep},' in open(page).read(), f"episode {ep} is not in {page}"   # the template silently falls back to its first episode


def render(k, path):
    subprocess.run(["nice", "-n", "19", "google-chrome", "--headless=new", "--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                    "--no-first-run", f"--user-data-dir={prof}", "--hide-scrollbars", "--window-size=1280,1200", "--virtual-time-budget=15000",
                    f"--screenshot={path}", f"file://{os.path.abspath(page)}?ep={ep}&k={k}&still=1280x960"], check=True, capture_output=True)
    img = Image.open(path).convert("RGB").crop((0, 0, 1280, 960))
    img.save(path)
    return np.asarray(img).astype(int)


def hsv(a):
    h = np.asarray(Image.fromarray(a.astype(np.uint8)).convert("HSV")).astype(float)
    return h[..., 0] * 360 / 255, h[..., 1] / 255, h[..., 2] / 255


# by hue, which survives the sim's shading and shadows (fixed RGB thresholds lost ~25 % of the shaded orange and the desaturated faces)
def orange(a):
    H, S, V = hsv(a)
    return (H >= 10) & (H <= 40) & (S > 0.5) & (V > 0.15)


def red_blue(a):
    H, S, V = hsv(a)
    return ((H < 8) | (H > 350) | ((H >= 200) & (H <= 250))) & (S > 0.5) & (V > 0.15)


masks = {"orange arm links": orange, "object+goal (red+blue faces)": red_blue}


def stats(ma, mb):
    if ma.sum() == 0 or mb.sum() == 0:
        return float("nan"), float("nan")
    ca, cb = np.argwhere(ma).mean(0), np.argwhere(mb).mean(0)
    return float(np.linalg.norm(ca - cb)), float((ma & mb).sum() / (ma | mb).sum())


print(f"episode {ep}: rows {s0}..{s0 + L - 1}; sim frame for row r = raw_index[r]")
print("| row (in episode) | replay row | mask | centroid err px | IoU | sim px | replay px |")
for r in rows:
    sim = np.asarray(Image.open(os.path.join(frames, f"{int(z['raw_index'][s0 + r]):06d}.png")).convert("RGB")).astype(int)
    for dr in (0, -3, 3):
        if not 0 <= r + dr < L:
            continue
        rep = render(r + dr, os.path.join(out, f"replay_r{r + dr}.png"))
        for name, f in masks.items():
            e, iou = stats(f(sim), f(rep))
            print(f"| {r} | {r + dr} | {name} | {e:.1f} | {iou:.3f} | {f(sim).sum()} | {f(rep).sum()} |")
        if dr == 0:
            Image.fromarray(np.concatenate([sim, rep, (sim + rep) // 2], axis=1).astype(np.uint8)).save(os.path.join(out, f"strip_r{r}.png"))
