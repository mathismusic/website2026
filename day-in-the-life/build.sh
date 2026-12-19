#!/bin/sh
# Rebuild every GLB in web/assets from the Blender scripts.
set -e
cd "$(dirname "$0")"
for script in scene_desk scene_boulder scene_cart scene_woods scene_reading scene_robot scene_humanoid build_avatar; do
  blender -b --factory-startup -P "blender/$script.py" > /dev/null
done
