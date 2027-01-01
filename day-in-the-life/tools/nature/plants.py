"""The undergrowth: ferns, shrubs and mossy rocks from Poly Haven's scans, thinned for the browser. Foliage is thinned by
dropping whole leaves at random and widening the rest to keep the plant's cover (stochastic simplification, Cook et al.
2007); rocks are simplified with meshoptimizer.

Run:  python tools/nature/plants.py <work> <out dir>      (needs node and the npm packages of tools/pack_assets.mjs)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pygltflib import GLTF2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from glb import GLB, bleed

ROCK_TRIANGLES = 900
SIMPLIFY = f"""import {{ MeshoptSimplifier as S }} from 'meshoptimizer';
import {{ readFileSync }} from 'node:fs';
await S.ready;
const {{ p, i }} = JSON.parse(readFileSync(0));
console.log(JSON.stringify([...S.simplify(new Uint32Array(i), new Float32Array(p), 3, {3 * ROCK_TRIANGLES}, 0.05)[0]]));"""


def load(folder):
    """{node: (positions, normals, uvs, triangles)} of a downloaded glTF."""
    g = GLTF2().load(str(folder / f"{folder.name}_1k.gltf"))
    data = [(folder / b.uri).read_bytes() for b in g.buffers]

    def read(i):
        a = g.accessors[i]
        view = g.bufferViews[a.bufferView]
        dtype, width = {5126: "f4", 5123: "u2", 5125: "u4"}[a.componentType], {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a.type]
        return np.frombuffer(data[view.buffer], dtype, a.count * width, (view.byteOffset or 0) + (a.byteOffset or 0)).reshape(-1, width)

    out = {}
    for node in g.nodes:
        if node.mesh is not None:
            p = g.meshes[node.mesh].primitives[0]
            out[node.name] = (read(p.attributes.POSITION) * np.array(node.scale or [1, 1, 1]), read(p.attributes.NORMAL),
                              read(p.attributes.TEXCOORD_0), read(p.indices).reshape(-1, 3))
    return out


def thin(P, N, UV, I, keep, widen, rng):
    """Keep a share of the leaves (connected pieces), each `widen` times as wide."""
    _, weld = np.unique(np.round(P, 5), axis=0, return_inverse=True)
    e, n = weld.ravel()[I], weld.max() + 1
    pairs = (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 2]])
    leaf = connected_components(coo_matrix((np.ones(2 * len(e)), pairs), (n, n)), directed=False)[1][weld.ravel()]
    leaves = np.unique(leaf)
    kept = np.isin(leaf, rng.choice(leaves, max(1, int(len(leaves) * keep)), replace=False))
    P = P.copy()
    for k in leaves:
        s = leaf == k
        q = (P[s] - P[s].mean(0))[:, [0, 2]]
        across = np.linalg.eigh(q.T @ q)[1][:, 0]  # the leaf's shorter horizontal direction
        P[np.ix_(s, [0, 2])] += np.outer(q @ across, across) * (widen - 1)
    used, J = np.unique(I[kept[I[:, 0]]], return_inverse=True)
    return P[used], N[used], UV[used], J.reshape(-1, 3)


def leaf_material(g, folder):
    a = Image.open(folder / "alpha.png")
    a = np.asarray(a.convert("I;16") if a.mode.startswith("I") else a.convert("L")).astype("f")
    colour = np.asarray(Image.open(folder / "textures" / f"{folder.name}_diff_1k.jpg").convert("RGB")).astype("f")
    image = bleed(Image.fromarray(np.dstack([colour, a / a.max() * 255]).astype("u1"), "RGBA"))
    return g.material("leaf", image.resize((512, 512), Image.LANCZOS), None, 0.7, cutout=True, quality=75)


def plant(g, name, source, material, up):
    """`up`: how far the normals lean to the sky, which lights a plant's leaves together."""
    P, N, UV, I = source
    n = N * (1 - up) + np.array([0, up, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    g.mesh(name, P, n, UV, I, material, 0.45 + 0.55 * (P[:, 1] / P[:, 1].max()).clip(0, 1))


def main(work, out):
    rng, g, models = np.random.default_rng(3), GLB(), work / "models"
    fern, m = load(models / "fern_02"), leaf_material(g, models / "fern_02")
    plant(g, "FernA_Leaf", thin(*fern["fern_02_c"], 0.5, 1.15, rng), m, 0.6)
    plant(g, "FernB_Leaf", fern["fern_02_a"], m, 0.6)
    plant(g, "FernC_Leaf", fern["fern_02_d"], m, 0.6)
    shrub, m = load(models / "shrub_02"), leaf_material(g, models / "shrub_02")
    plant(g, "ShrubA_Leaf", thin(*shrub["shrub_02_a"], 0.45, 1.5, rng), m, 0.4)
    plant(g, "ShrubB_Leaf", thin(*shrub["shrub_02_b"], 0.5, 1.5, rng), m, 0.4)

    folder = models / "rock_moss_set_02"
    rocks, photo = load(folder), lambda kind: Image.open(folder / "textures" / f"rock_moss_set_02_{kind}_1k.jpg")
    m = g.material("rock", photo("diff"), photo("nor_gl").resize((512, 512)), 0.9, quality=75)
    for name, scan in (("RockA", "rock08"), ("RockB", "rock12"), ("RockC", "rock11")):
        P, N, UV, I = rocks[f"rock_moss_set_02_{scan}"]
        mesh = json.dumps({"p": P.astype(float).ravel().tolist(), "i": I.ravel().tolist()})
        run = subprocess.run(["node", "--input-type=module", "-e", SIMPLIFY], input=mesh, capture_output=True, text=True,
                             check=True, cwd=Path(__file__).parent)
        used, J = np.unique(json.loads(run.stdout), return_inverse=True)
        g.mesh(f"{name}_Rock", P[used] - [0, P[used, 1].min() + 0.12, 0], N[used], UV[used], J.reshape(-1, 3), m)  # sunk 12 cm
    g.save(out / "plants.glb")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
