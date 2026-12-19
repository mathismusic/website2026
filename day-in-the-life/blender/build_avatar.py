"""Build the shared avatar with every motion clip -> web/assets/avatar.glb.

Run:  blender -b --factory-startup -P blender/build_avatar.py

Each clip is in its own scene's local coordinates; the web page places the
avatar's root at that scene's origin while the clip plays.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's dir

import bpy

import avatar
import scene_boulder
import scene_desk
import scene_reading
import scene_teleop
import scene_woods

avatar.reset_scene()
# The ascent's holds come from ray-casting the boulder, so build it here too
# (same deterministic code as boulder.glb), then remove it before export.
rock = scene_boulder.build_rock()
points, top_z = scene_boulder.route(rock)
bpy.data.objects.remove(rock)

arm = avatar.build()
avatar.record_clip(arm, scene_desk.typing_pose, scene_desk.TYPING_FRAMES, "typing")
pose, frames = scene_boulder.ascent(points, top_z)
avatar.record_clip(arm, pose, frames, "ascent")
avatar.record_clip(arm, scene_woods.run_pose, scene_woods.RUN_FRAMES, "run")
avatar.record_clip(arm, scene_reading.reading_pose, scene_reading.READING_FRAMES, "reading")
avatar.record_clip(arm, scene_teleop.teleop_pose, scene_teleop.TELEOP_FRAMES, "teleop")  # robot cell's frame
arm.animation_data.action = None  # export the rest pose as the default, not the last clip
avatar.export("avatar")
