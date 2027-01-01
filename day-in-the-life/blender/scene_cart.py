"""The coaster car the viewer rides in, and the rider's seated pose (recorded onto the avatar by build_avatar.py).

Run:  blender -b --factory-startup -P blender/scene_cart.py   (-> cart.glb)

Origin = centre of the track at rail-top height; the car faces +Y (glTF -Z). The empty "Eye" marks the rider's eye
position; the web camera sits there.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy
from mathutils import Vector

import avatar
from shapes import PALETTE, cushion, cylinder, finish, material, shade_contacts, smooth_and_apply, soft_box, tube

RAIL_X = 0.40  # rails at +-RAIL_X; must match RAIL_HALF_GAUGE in web/main.js
RAIL_R = 0.04  # the rails' radius, their tops at z = 0 (web/track.js)
EYE = (0, -0.15, 1.12)
FLOOR = 0.19
RIDE_FRAMES = 1

# The rider: hips on the seat, upright, feet on the floor under the cowl, hands closed on the lap bar's grips.
HIPS = Vector((0, -0.27, 0.335))
SEAT_TOP = HIPS.z - avatar.SEAT_DEPTH
GRIP = Vector((0.20, 0.13, 0.665))  # the right grip's centre (the left mirrors it)

PALETTE.update({"paint": (0.42, 0.035, 0.025), "vinyl": (0.022, 0.022, 0.025), "rubber": (0.02, 0.02, 0.02),
                "steel": (0.42, 0.43, 0.45), "wheel": (0.30, 0.10, 0.03), "carpet": (0.05, 0.05, 0.055)})


def surfaces():
    """Automotive paint under lacquer, vinyl, rubber, brushed steel, polyurethane tyres."""
    for name, roughness, metallic, coat in (("paint", 0.5, 0.25, 1.0), ("vinyl", 0.5, 0, 0), ("rubber", 0.85, 0, 0),
                                            ("steel", 0.32, 1, 0), ("wheel", 0.5, 0, 0), ("carpet", 0.95, 0, 0)):
        bsdf = material(name).node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.06


def shell():
    """The moulded body: a rounded hull with an opening for the rider, and a rubber edge round the opening."""
    front, back, nx, ny = 0.86, -0.66, 56, 48
    verts, faces = [], []
    for j in range(ny + 1):
        y = back + (front - back) * (0.5 - 0.5 * math.cos(math.pi * j / ny))
        v = (y - (front + back) / 2) / ((front - back) / 2)
        taper = max(0.0, 1 - abs(v) ** (2.4 if v > 0 else 6)) ** (1 / (2.4 if v > 0 else 6))
        half = 0.445 * (0.25 + 0.75 * taper) if 0 < j < ny else 0.1
        nose = max(0.0, (y - 0.25) / (front - 0.25))
        top, bottom = 0.60 - 0.24 * nose ** 1.8, 0.13 + 0.10 * nose ** 2
        zc, h = (top + bottom) / 2, (top - bottom) / 2 * (0.35 + 0.65 * taper)
        for i in range(nx):
            a = 2 * math.pi * i / nx
            c, s, k = math.cos(a), math.sin(a), 2 / 3.4
            verts.append((half * math.copysign(abs(c) ** k, c), y, zc + h * math.copysign(abs(s) ** k, s)))
    inside = lambda f: all(-0.56 < verts[q][1] < 0.34 and abs(verts[q][0]) < 0.375 and verts[q][2] > 0.40 for q in f)
    for j in range(ny):
        for i in range(nx):
            f = (j * nx + i, j * nx + (i + 1) % nx, (j + 1) * nx + (i + 1) % nx, (j + 1) * nx + i)
            if not inside(f):
                faces.append(f[::-1])
    faces += [tuple(range(nx)), tuple(range(ny * nx, (ny + 1) * nx))[::-1]]
    me = bpy.data.meshes.new("Shell")
    me.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Shell", me)
    bpy.context.scene.collection.objects.link(obj)

    # The opening's edge, in order, smoothed into the curve of the rubber trim; the shell's edge follows it.
    open_edges = {}
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            count[tuple(sorted((a, b)))] = count.get(tuple(sorted((a, b))), 0) + 1
    for (a, b), n in count.items():
        if n == 1:
            open_edges.setdefault(a, []).append(b)
            open_edges.setdefault(b, []).append(a)
    loop = [next(iter(open_edges))]
    while True:
        nxt = [q for q in open_edges[loop[-1]] if q not in loop[-2:] and q != loop[0]]
        if not nxt or (len(loop) > 2 and loop[0] in open_edges[loop[-1]] and nxt[0] in loop):
            break
        loop.append(nxt[0])
    pts = [Vector(verts[q]) for q in loop]
    for _ in range(10):
        pts = [(pts[k - 1] + 2 * pts[k] + pts[(k + 1) % len(pts)]) / 4 for k in range(len(pts))]
    for q, p in zip(loop, pts):
        me.vertices[q].co = p
    solid = obj.modifiers.new("Thick", "SOLIDIFY")
    solid.thickness, solid.offset = 0.018, -1
    finish(smooth_and_apply(obj), "Shell", "paint")
    tube("ShellTrim", pts[::2], 0.013, "rubber", closed=True)


def wheels():
    """At each corner a bogie clasps the rail: a running wheel on top, a guide wheel outside, an up-stop wheel below."""
    for i, (sx, y) in enumerate([(-1, -0.4), (1, -0.4), (-1, 0.4), (1, 0.4)]):
        x = sx * RAIL_X
        run = cylinder(f"Wheel{i}", (x, y, 0.06), 0.06, 0.05, "wheel")
        run.rotation_euler = (0, math.pi / 2, 0)
        cylinder(f"GuideWheel{i}", (x + sx * (RAIL_R + 0.045), y + 0.07, -RAIL_R), 0.045, 0.04, "wheel")
        under = cylinder(f"UpstopWheel{i}", (x, y - 0.02, -2 * RAIL_R - 0.035), 0.035, 0.04, "wheel")
        under.rotation_euler = (0, math.pi / 2, 0)
        for name, wheel, r in ((f"Hub{i}", run, 0.026), (f"UpstopHub{i}", under, 0.015)):
            hub = cylinder(name, wheel.location, r, 0.056, "steel")
            hub.rotation_euler = (0, math.pi / 2, 0)
        soft_box(f"BogieSide{i}", (x + sx * 0.142, y + 0.025, 0.005), (0.014, 0.17, 0.27), "rubber", 0.006)
        soft_box(f"BogieTop{i}", (x - sx * 0.02, y + 0.025, 0.137), (0.34, 0.15, 0.02), "rubber", 0.006)
        soft_box(f"BogieFoot{i}", (x + sx * 0.08, y - 0.02, -2 * RAIL_R - 0.035), (0.13, 0.03, 0.03), "rubber", 0.006)
    for sx in (-1, 1):
        soft_box(f"Frame{sx}", (sx * 0.22, 0, 0.115), (0.06, 1.06, 0.07), "rubber", 0.008)
    for y in (-0.4, 0.4):
        axle = cylinder(f"Axle{y:g}", (0, y, 0.10), 0.022, 0.86, "steel")
        axle.rotation_euler = (0, math.pi / 2, 0)


def interior():
    soft_box("Floor", (0, 0.0, FLOOR - 0.01), (0.66, 1.06, 0.02), "carpet", 0.004)
    cushion("Seat", (0, -0.20, SEAT_TOP - 0.05), (0.50, 0.46, 0.11), "vinyl")
    back = cushion("SeatBack", (0, -0.445, 0.46), (0.50, 0.10, 0.44), "vinyl")
    back.rotation_euler = (math.radians(6), 0, 0)
    for s, side in ((-1, "L"), (1, "R")):
        cushion(f"SeatBolster{side}", (s * 0.255, -0.20, SEAT_TOP - 0.015), (0.08, 0.44, 0.12), "vinyl")
        wing = cushion(f"BackBolster{side}", (s * 0.255, -0.40, 0.45), (0.08, 0.13, 0.36), "vinyl")
        wing.rotation_euler = (math.radians(6), 0, 0)
    # The restraint: two arms from the floor hinge at the front, a padded bar over the thighs, two upright grips.
    for s, side in ((-1, "L"), (1, "R")):
        tube(f"LapArm{side}", [(s * 0.30, 0.42, 0.25), (s * 0.30, 0.34, 0.46), (s * 0.295, 0.18, 0.575), (s * 0.27, 0.05, 0.585)], 0.017, "steel")
        g = Vector((s * GRIP.x, GRIP.y, GRIP.z))
        tube(f"GripPost{side}", [(g.x, 0.045, 0.585), (g.x, 0.09, 0.61), (g.x, 0.125, 0.645)], 0.012, "steel")
    tube("GripBar", [(-0.275, GRIP.y, GRIP.z), (0, GRIP.y + 0.012, GRIP.z), (0.275, GRIP.y, GRIP.z)], 0.012, "steel")
    for s, side in ((-1, "L"), (1, "R")):
        tube(f"Grip{side}", [(s * 0.13, GRIP.y + 0.003, GRIP.z), (s * 0.27, GRIP.y, GRIP.z)], 0.0165, "rubber")
    cushion("LapBar", (0, 0.045, 0.578), (0.52, 0.085, 0.075), "vinyl")


def riding_pose(_):
    side = avatar.side_vec
    up = Vector((0, -0.05, 1)).normalized()
    fwd = Vector((0, 1, 0.05))
    limbs = {}
    for s in ("left", "right"):
        # Over the bar, palm down, fingers curled round it: the bar crosses the palm 9 cm from the wrist.
        hand = Vector((-0.106, 0.994, -0.035)).normalized()
        tip = GRIP + Vector((0, 0.005, 0.036)) + (avatar.HAND - 0.088) * hand
        limbs[f"{s}Arm"] = (side(s, tip), side(s, hand), side(s, Vector((0.75, -0.35, -0.55))), side(s, Vector((0, -0.026, -1))))
        limbs[f"{s}Leg"] = (side(s, Vector((0.15, 0.72, FLOOR + avatar.TOE_HEIGHT + 0.03))), side(s, Vector((0.05, 1, -0.05))), side(s, Vector((0.12, 0.2, 1))))
    trunk = {b: (up, fwd) for b in ("hips", "spine", "chest", "neck", "head")}
    # Fitted to the skinned hand: each phalanx's skin rests on the rubber (tests/test_cart_glb.py), the thumb along the top.
    curl = {"Index": (57, 52, 35), "Middle": (71, 49, 38), "Ring": (68, 43, 35), "Little": (62, 28, 26), "Thumb": (0, 10, 0)}
    return {"hips": HIPS, "trunk": trunk, "limbs": limbs, "fingers": {"left": curl, "right": curl}}


def build_cart():
    surfaces()
    shell()
    wheels()
    interior()
    eye = bpy.data.objects.new("Eye", None)
    eye.location = EYE
    bpy.context.scene.collection.objects.link(eye)


if __name__ == "__main__":
    avatar.reset_scene()
    build_cart()
    shade_contacts()
    avatar.export("cart")
