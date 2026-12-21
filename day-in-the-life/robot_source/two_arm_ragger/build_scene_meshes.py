"""build_scene_meshes.py <assets_dir> <export.npz> <out.json>: the two-arm scene's visual meshes in the cube package's encoding.
Arm/hand meshes come from the URDF the sim loaded (urdf/kuka_allegro_description/kuka_allegro_touch_sensor.urdf). Isaac Gym loads
it with collapse_fixed_joints=True, so a link joined by a fixed joint has no body of its own: its visuals are moved into the frame of
the nearest ancestor that is a body (the body list comes from the export), through the fixed joints' origins. Every mesh is written
in its body's frame (vertex = T_body<-link * T_link<-visual * v), so a viewer applies the body's pose and nothing else.
Object and goal: the generated cuboid = cube_multicolor.obj (unit cube) scaled per axis by object_base_size * scale, one entry per
face colour. Table: a 1.1 x 0.4 x 0.3 box at its fixed pose, under "static" (env frame)."""
import base64
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

assets, src, out = sys.argv[1:4]
Q = 5e-5            # metres per int16 step (+-1.64 m)
CELL = 0.0015       # vertex-clustering cell [m]
URDF = os.path.join(assets, "urdf/kuka_allegro_description/kuka_allegro_touch_sensor.urdf")
z = np.load(src, allow_pickle=True)
names = [str(n) for n in z["body_names"]]


def rpy_xyz(el):
    if el is None:
        return np.eye(4)
    r, p, y = [float(v) for v in el.get("rpy", "0 0 0").split()]
    t = [float(v) for v in el.get("xyz", "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]   # URDF: R = Rz(yaw) Ry(pitch) Rx(roll)
    T[:3, 3] = t
    return T


def load_obj(path):
    """(vertices, [(material, faces)]); polygons fan-triangulated."""
    V, groups, cur = [], [], None
    for line in open(path):
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(a) for a in s[1:4]])
        elif s[0] == "usemtl":
            cur = s[1]
        elif s[0] == "f":
            idx = [int(a.split("/")[0]) for a in s[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            if not groups or groups[-1][0] != cur:
                groups.append((cur, []))
            groups[-1][1].extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))
    return np.array(V, float), [(m, np.array(f, np.int64)) for m, f in groups]


def cluster(V, F, cell):
    """Vertex clustering: merge vertices in the same cell (mean position), drop collapsed and duplicate triangles."""
    key = np.floor(V / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    Vc = np.zeros((n, 3))
    np.add.at(Vc, inv, V)
    Vc /= np.bincount(inv, minlength=n)[:, None]
    Fc = inv[F]
    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])]
    first = np.unique(np.sort(Fc, axis=1), axis=0, return_index=True)[1]
    Fc = Fc[np.sort(first)]
    used = np.unique(Fc)
    remap = -np.ones(n, np.int64)
    remap[used] = np.arange(len(used))
    return Vc[used], remap[Fc]


def encode(V, F):
    p = np.round(V / Q)
    assert np.abs(p).max() < 32767, "mesh exceeds the int16 range"
    return {"p": base64.b64encode(p.astype("<i2").tobytes()).decode(), "i": base64.b64encode(F.astype("<u4").tobytes()).decode(),
            "nv": int(len(V)), "nf": int(len(F))}


def apply(T, V):
    return V @ T[:3, :3].T + T[:3, 3]


meshes = []
root = ET.parse(URDF).getroot()
colors = {m.get("name"): [float(c) for c in m.find("color").get("rgba").split()[:3]]
          for m in root.findall("material") if m.find("color") is not None}
parent = {j.find("child").get("link"): (j.find("parent").get("link"), j.get("type"), rpy_xyz(j.find("origin")))
          for j in root.findall("joint")}
for actor in ("arm0", "arm1"):
    bodies = {n.split("/", 1)[1] for n in names if n.startswith(actor + "/")}
    for link in root.findall("link"):
        ln = link.get("name")
        T, b = np.eye(4), ln
        while b not in bodies:                      # climb fixed joints to the body this link was merged into
            pb, jt, Tj = parent[b]
            assert jt == "fixed", f"{ln}: reached a {jt} joint before a body"
            T, b = Tj @ T, pb
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            fn = mesh.get("filename")
            path = next(p for p in (os.path.join(os.path.dirname(URDF), fn), os.path.join(os.path.dirname(URDF), "..", fn))
                        if os.path.exists(p))
            sc = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
            V, groups = load_obj(path)
            Tv = T @ rpy_xyz(vis.find("origin"))
            mat = vis.find("material")
            inline = mat.find("color") if mat is not None else None   # a colour inside the visual overrides the named material
            col = ([float(c) for c in inline.get("rgba").split()[:3]] if inline is not None
                   else colors.get(mat.get("name") if mat is not None else None, [0.6, 0.6, 0.6]))
            F = np.concatenate([f for _, f in groups])
            Vb, Fb = cluster(apply(Tv, V * sc), F, CELL)
            meshes.append({"body": f"{actor}/{b}", "color": col, "from_link": ln, "faces_before": int(len(F)),
                           "mesh": encode(Vb, Fb)})

mtl = {}
cur = None
for line in open(os.path.join(assets, "urdf/objects/meshes/cube_multicolor.mtl")):
    s = line.split()
    if s and s[0] == "newmtl":
        cur = s[1]
    elif s and s[0] == "Kd":
        mtl[cur] = [float(a) for a in s[1:4]]
size = float(z["object_base_size"]) * np.asarray(z["object_scale"], float)
V, groups = load_obj(os.path.join(assets, "urdf/objects/meshes/cube_multicolor.obj"))
for key in ("object/object", "goal_object/object"):
    for m, F in groups:
        meshes.append({"body": key, "color": mtl[m], "faces_before": int(len(F)), "mesh": encode(V * size, F)})

table_pose = np.asarray(z["table_pose"], float)     # [x y z qx qy qz qw], fixed
assert np.allclose(table_pose[3:], [0, 0, 0, 1], atol=1e-6)
hx, hy, hz = 1.1 / 2, 0.4 / 2, 0.3 / 2
BV = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + table_pose[:3]
BF = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2],
               [1, 3, 7], [1, 7, 5]])[:, ::-1]   # wound outward (counter-clockwise seen from outside), as three.js FrontSide expects
BV, BF = BV[BF].reshape(-1, 3), np.arange(36).reshape(12, 3)   # unshared vertices: computeVertexNormals then gives flat faces, not a rounded box
meshes.append({"body": "static", "color": [0.92, 0.92, 0.92], "faces_before": 12, "mesh": encode(BV, BF)})   # no URDF material: the sim draws it white

cam = json.loads(str(z["camera"])) or {"pos": [0.0, -2.6, 1.6], "target": [0.0, 0.0, 0.6], "hfov_deg": 60.0}   # the sim camera
scene = {"mesh_q": Q, "body_names": names, "camera": {k: cam[k] for k in ("pos", "target", "hfov_deg")}, "meshes": meshes}
json.dump(scene, open(out, "w"))
print(f"{out}: {len(meshes)} meshes, {sum(m['mesh']['nf'] for m in meshes)} faces "
      f"(from {sum(m['faces_before'] for m in meshes)}), {os.path.getsize(out) / 1e6:.2f} MB")
