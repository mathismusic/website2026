"""Bake a scanned tree into a "billboard cloud" (Decoret et al. 2003): its trunk and limbs simplified, and its twigs, far
too many to draw, grouped into clusters that are each drawn on one or two flat cards. All the cards share one atlas,
photographed in a single orthographic render of the real twigs laid flat.

Run:  blender -b <tree.blend> -P tools/nature/bake_tree.py -- <object> <out> <solid material> <clusters> <solid triangles> <atlas px> <min limb m>
      (-> <out>_atlas.png, <out>.json (the cards), <out>_solid.npz (trunk and limbs); trees.py assembles them)
"""
import json
import sys

import bpy
import numpy as np

OBJECT, OUT, SOLID, CLUSTERS, SOLID_TRIANGLES, ATLAS, LIMB = sys.argv[sys.argv.index("--") + 1:]
CLUSTERS, SOLID_TRIANGLES, ATLAS, LIMB = int(CLUSTERS), int(SOLID_TRIANGLES), int(ATLAS), float(LIMB)
MARGIN = 6        # px around each card in the atlas
THICK = 0.12      # a cluster whose third extent (variance) exceeds this share of its second gets a second card across it
LIMB_AREA = 0.004  # a limb is kept solid if it has this share of the wood's area


def column(collection, attribute, width, dtype=float):
    out = np.empty(len(collection) * width, dtype)
    collection.foreach_get(attribute, out)
    return out.reshape(-1, width) if width > 1 else out


def islands(edges, n):
    """A label for each vertex, the same across everything connected by edges."""
    label = np.arange(n)
    while True:
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        new = label.copy()
        np.minimum.at(new, edges[:, 0], low)
        np.minimum.at(new, edges[:, 1], low)
        new = new[new]
        if (new == label).all():
            return np.unique(label, return_inverse=True)[1]
        label = new


def triangle_areas(P):
    return np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2


def cluster(centres, weights, k):
    """k-means++, weighted: a cluster for each centre."""
    rng = np.random.default_rng(1)
    distance = lambda A, B: ((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T).clip(0)
    means = centres[rng.choice(len(centres), 1, p=weights / weights.sum())]
    nearest = distance(centres, means)[:, 0]
    for _ in range(k - 1):
        pick = centres[rng.choice(len(centres), p=nearest * weights / (nearest * weights).sum())]
        means = np.vstack([means, pick])
        nearest = np.minimum(nearest, ((centres - pick) ** 2).sum(1))
    for _ in range(25):
        own = np.concatenate([distance(centres[i:i + 20000], means).argmin(1) for i in range(0, len(centres), 20000)])
        for j in range(k):
            if (own == j).any():
                means[j] = np.average(centres[own == j], axis=0, weights=weights[own == j])
    return own


def make_cards(P, area, own):
    """For each cluster of triangles, the plane of its two widest directions, and for thick ones a second across it."""
    cards = []
    for k in range(CLUSTERS):
        s = own == k
        if not s.any():
            continue
        centre = np.average(P[s].mean(1), axis=0, weights=area[s])
        q = P[s].mean(1) - centre
        spread, axes = np.linalg.eigh((q * area[s][:, None]).T @ q / area[s].sum())
        a3, a2, a1 = axes.T
        points = P[s].reshape(-1, 3) - centre
        for x, y in [(a1, a2)] + ([(a1, a3)] if spread[0] > THICK * spread[1] else []):
            y = -y if y[2] < 0 else y
            u, v = points @ x, points @ y
            cards.append({"k": k, "o": centre, "x": x, "y": y, "z": np.cross(x, y), "u": [u.min(), u.max()], "v": [v.min(), v.max()]})
    return cards


def pack(cards, scale):
    """Shelves of cards at `scale` px per m, tallest first: each one's corner in the atlas, or None if they don't fit."""
    x = y = shelf = 0
    at = {}
    for i in np.argsort([-(c["v"][1] - c["v"][0]) for c in cards]):
        w, h = ((c[1] - c[0]) * scale + 2 * MARGIN for c in (cards[i]["u"], cards[i]["v"]))
        if w > ATLAS:
            return None
        if x + w > ATLAS:
            x, y, shelf = 0, y + shelf, 0
        if y + h > ATLAS:
            return None
        at[i] = (x + MARGIN, y + MARGIN)
        x, shelf = x + w, max(shelf, h)
    return at


def new_mesh(name, positions, corners, uvs, material_index, materials):
    n = len(corners) // 3
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(positions))
    me.vertices.foreach_set("co", positions.astype("f").ravel())
    me.loops.add(3 * n)
    me.loops.foreach_set("vertex_index", corners)
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(n) * 3)
    for m in materials:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", material_index)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype("f").ravel())
    me.update(calc_edges=True)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def images(tree):
    for n in tree.nodes:
        if n.type == "TEX_IMAGE" and n.image:
            yield n.image
        if n.type == "GROUP" and n.node_tree:
            yield from images(n.node_tree)


def unlit(source):
    """The material's colour photo and cutout alone, without any lighting."""
    found = {i.name: i for i in images(source.node_tree)}
    colour = next(i for n, i in found.items() if "diff" in n)
    alpha = next((i for n, i in found.items() if "alpha" in n), None)
    mat = bpy.data.materials.new(source.name + "_flat")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node, link = tree.nodes.new, tree.links.new
    photo, emit, out = node("ShaderNodeTexImage"), node("ShaderNodeEmission"), node("ShaderNodeOutputMaterial")
    photo.image = colour
    link(photo.outputs[0], emit.inputs[0])
    if not alpha:
        link(emit.outputs[0], out.inputs[0])
        return mat
    cut, inside, mix = node("ShaderNodeTexImage"), node("ShaderNodeMath"), node("ShaderNodeMixShader")
    cut.image, alpha.colorspace_settings.name = alpha, "Non-Color"
    inside.operation, inside.inputs[1].default_value = "GREATER_THAN", 0.4
    link(cut.outputs[0], inside.inputs[0])
    link(inside.outputs[0], mix.inputs[0])
    link(node("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    link(emit.outputs[0], mix.inputs[2])
    link(mix.outputs[0], out.inputs[0])
    return mat


def photograph(path):
    """The atlas: the unit square of the current scene seen from above, on a transparent background."""
    scene = bpy.context.scene
    scene.camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(scene.camera)
    scene.camera.location, scene.camera.data.clip_end = (0.5, 0.5, 50), 100
    scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 1
    scene.render.engine, scene.eevee.taa_render_samples = "BLENDER_EEVEE", 32
    scene.render.resolution_x = scene.render.resolution_y = ATLAS
    scene.render.film_transparent, scene.render.filter_size = True, 0.8
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def simplify(obj, triangles, weld=0):
    select([obj])
    if weld:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=weld)
        bpy.ops.mesh.dissolve_degenerate(threshold=weld / 4)
        bpy.ops.object.mode_set(mode="OBJECT")
    if len(obj.data.polygons) > triangles:
        d = obj.modifiers.new("Simplify", "DECIMATE")
        d.ratio, d.use_collapse_triangulate = triangles / len(obj.data.polygons), True
        bpy.ops.object.modifier_apply(modifier=d.name)


def simplify_apart(obj):
    """The jacaranda's limbs are thousands of separate tube rings: weld and simplify them apart from its trunk."""
    select([obj])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = [p for p in bpy.context.scene.collection.objects if p.name.startswith("Trunk") and len(p.data.polygons)]
    for p in parts:
        trunk = p.data.materials[p.data.polygons[0].material_index].name.endswith("trunk")
        simplify(p, SOLID_TRIANGLES // 3 if trunk else SOLID_TRIANGLES * 2 // 3, 0 if trunk else 0.03)
    select(parts)
    bpy.ops.object.join()
    return parts[0]


tree = bpy.data.objects[OBJECT]
me = tree.data
me.calc_loop_triangles()
V = column(me.vertices, "co", 3) * np.array(tree.scale)
T, corners = column(me.loop_triangles, "vertices", 3, int), column(me.loop_triangles, "loops", 3, int)
material = column(me.loop_triangles, "material_index", 1, int)
uv = me.attributes["UVMap"]
UV = column(uv.data, "vector", 3 if uv.data_type == "FLOAT_VECTOR" else 2)[:, :2]
names = [m.name if m else "" for m in me.materials]

# What stays solid: the trunk, and the limbs that are long and thick enough. The rest is foliage.
island = islands(column(me.edges, "vertices", 2, int), len(V))
lo, hi = np.full((island.max() + 1, 3), 1e9), np.full((island.max() + 1, 3), -1e9)
np.minimum.at(lo, island, V)
np.maximum.at(hi, island, V)
piece = island[T[:, 0]]
made_of = lambda *words: np.isin(material, [i for i, n in enumerate(names) if any(w in n for w in words)])
wood = np.bincount(piece, weights=triangle_areas(V[T]) * ~made_of("twig", "lea"), minlength=len(lo))
limb = (np.linalg.norm(hi - lo, axis=1) > LIMB) & (wood > LIMB_AREA * wood.sum())
solid = made_of(SOLID) | (~made_of("twig", "lea") & limb[piece])

P = V[T[~solid]]
area = triangle_areas(P)
_, twig = np.unique(piece[~solid], return_inverse=True)
weights, centres = np.zeros(twig.max() + 1), np.zeros((twig.max() + 1, 3))
np.add.at(weights, twig, area)
np.add.at(centres, twig, P.mean(1) * area[:, None])
own = cluster(centres / (weights[:, None] + 1e-12), weights, CLUSTERS)[twig]
cards = make_cards(P, area, own)
low, high = 1, 2000  # px per m
for _ in range(30):
    mid = (low + high) / 2
    low, high = (mid, high) if pack(cards, mid) else (low, mid)
scale, at = low, pack(cards, low)

laid, uvs, mats = [], [], []
for i, c in enumerate(cards):
    s = own == c["k"]
    q, (x0, y0) = P[s].reshape(-1, 3) - c["o"], at[i]
    laid.append(np.c_[(q @ c["x"] - c["u"][0]) * scale + x0, (q @ c["y"] - c["v"][0]) * scale + y0, (q @ c["z"]) * scale])
    uvs.append(UV[corners[~solid][s].reshape(-1)])
    mats.append(material[~solid][s])
laid = np.vstack(laid) / ATLAS
bpy.context.window.scene = bpy.data.scenes.new("bake")
new_mesh("Foliage", laid, np.arange(len(laid)), np.vstack(uvs), np.concatenate(mats), [unlit(m) if m else None for m in me.materials])
photograph(OUT + "_atlas.png")
size = lambda span: (span[1] - span[0]) * scale
json.dump({"cards": [{"o": c["o"].tolist(), "x": c["x"].tolist(), "y": c["y"].tolist(), "z": c["z"].tolist(), "u": c["u"], "v": c["v"],
                      "uv": [at[i][0] / ATLAS, at[i][1] / ATLAS, (at[i][0] + size(c["u"])) / ATLAS, (at[i][1] + size(c["v"])) / ATLAS]}
                     for i, c in enumerate(cards)], "names": names}, open(OUT + ".json", "w"))

used, corner = np.unique(T[solid], return_inverse=True)
trunk = new_mesh("Trunk", V[used], corner.reshape(-1), UV[corners[solid].reshape(-1)], material[solid], me.materials)
trunk.data.validate()
if OBJECT.startswith("jacaranda"):
    trunk = simplify_apart(trunk)
else:
    simplify(trunk, SOLID_TRIANGLES)
bpy.ops.object.shade_smooth()
out = trunk.data
out.calc_loop_triangles()
np.savez(OUT + "_solid.npz", loops=column(out.loop_triangles, "loops", 3, int), lv=column(out.loops, "vertex_index", 1, int),
         co=column(out.vertices, "co", 3), no=column(out.vertices, "normal", 3), uv=column(out.uv_layers.active.data, "uv", 2),
         mi=column(out.loop_triangles, "material_index", 1, int))
print("TREE", OBJECT, "cards", len(cards), "triangles", len(out.loop_triangles))
