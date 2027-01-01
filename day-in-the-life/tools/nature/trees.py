"""Assemble each tree bake_tree.py baked into a GLB of three meshes: Trunk, Limb and Leaf (the cards).

Run:  python tools/nature/trees.py <work> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from glb import GLB, bleed

# name: the scan, its trunk's and limbs' textures, how the limbs' texture repeats, scale, which material is the trunk
TREES = {
    "firA": ("fir_tree_01", "fir_tree_01_trunk_a", "fir_tree_01_bark", (1.2, 0.1), 1, "trunk"),
    "firB": ("fir_tree_01", "fir_tree_01_trunk_b", "fir_tree_01_bark", (1.2, 0.1), 1, "trunk"),
    "pineA": ("pine_tree_01", "pine_tree_01_trunk_a", "pine_tree_01_bark", (1.2, 0.1), 1, "trunk"),
    "leafL": ("jacaranda_tree", "jacaranda_tree_trunk", "jacaranda_tree_branches", (1, 1), 0.7, "trunk"),
    "leafS": ("tree_small_02", "tree_small_02", "tree_small_02_branch", (3, 0.6), 1.25, "trunk"),
    "sapa": ("fir_sapling_medium", "fir_sapling_medium_branches", None, (1, 1), 1, "branches"),
    "sapc": ("fir_sapling_medium", "fir_sapling_medium_branches", None, (1, 1), 1, "branches"),
}
y_up = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)


def crown_shading(P):
    """Normals and shade that make the flat cards read as one rounded crown, darker towards its core."""
    centre = P.reshape(-1, 4, 3).mean(1)
    y, r = centre[:, 1], np.hypot(centre[:, 0], centre[:, 2])
    lo, hi = y.min(), y.max()
    bins = np.linspace(lo, hi, 9)
    layers = [(y >= a) & (y <= b) for a, b in zip(bins[:-1], bins[1:])]
    radius = np.array([np.percentile(r[s], 90) if s.any() else 0.5 for s in layers]).clip(0.3)
    R = np.interp(P[:, 1], (bins[1:] + bins[:-1]) / 2, radius)
    out, h = np.hypot(P[:, 0], P[:, 2]) / R, (P[:, 1] - lo) / (hi - lo)
    n = np.c_[P[:, 0] / R, 0.35 + 0.9 * (h - 0.3), P[:, 2] / R]
    shade = 0.42 + 0.58 * np.maximum(out.clip(0, 1) ** 1.3, ((h - 0.75) * 4).clip(0, 1))
    return n / np.linalg.norm(n, axis=1, keepdims=True), shade


def tree(work, out, name):
    scan, trunk, limb, limb_uv, scale, trunk_material = TREES[name]
    solid, baked, g = np.load(work / f"{name}_solid.npz"), json.loads((work / f"{name}.json").read_text()), GLB()
    folder = work / "models" / scan / "textures"
    photo = lambda file, px: Image.open(folder / file).convert("RGB").resize((px, px), Image.LANCZOS)
    leaves = bleed(Image.open(work / f"{name}_atlas.png").convert("RGBA"))
    if name == "leafS":  # thin-stemmed: no normal map
        bark = g.material("trunk", photo(f"{trunk}_diff_1k.jpg", 512), quality=72)
    else:
        bark = g.material("trunk", photo(f"{trunk}_diff_1k.png", 512), photo(f"{trunk}_nor_gl_1k.png", 512), quality=72)
    limbs = g.material("limb", photo(f"{limb}_diff_1k.png", 256), quality=72) if limb else bark

    is_trunk = np.array([trunk_material in baked["names"][k] for k in solid["mi"]])
    for part, material, faces, repeat in (("Trunk", bark, is_trunk, (1, 1)), ("Limb", limbs, ~is_trunk, limb_uv)):
        if not faces.any():
            continue
        loops = solid["loops"][faces].ravel()
        vertex, uv = solid["lv"][loops], solid["uv"][loops] * np.array(repeat)
        uv = np.c_[uv[:, 0], 1 - uv[:, 1]]
        key = np.c_[vertex, np.round(uv * 4096)].astype(int)
        _, first, corners = np.unique(key, axis=0, return_index=True, return_inverse=True)
        g.mesh(part, y_up(solid["co"][vertex[first]]) * scale, y_up(solid["no"][vertex[first]]), uv[first],
               corners.reshape(-1, 3), material)

    P, UV, I = [], [], []
    for k, card in enumerate(baked["cards"]):
        o, x, y = (np.array(card[i]) for i in "oxy")
        (u0, u1), (v0, v1), (a0, b0, a1, b1) = card["u"], card["v"], card["uv"]
        P += [o + x * u + y * v for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        UV += [(a0, 1 - b0), (a1, 1 - b0), (a1, 1 - b1), (a0, 1 - b1)]
        I += [(4 * k, 4 * k + 1, 4 * k + 2), (4 * k, 4 * k + 2, 4 * k + 3)]
    P = y_up(np.array(P)) * scale
    normals, shade = crown_shading(P)
    g.mesh("Leaf", P, normals, np.array(UV), np.array(I), g.material("leaf", leaves, None, 0.75, cutout=True, quality=70), shade)
    g.save(out / f"{name}.glb")


if __name__ == "__main__":
    for name in TREES:
        tree(Path(sys.argv[1]), Path(sys.argv[2]), name)
