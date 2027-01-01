#!/bin/sh
# Rebuild every model from the Blender scripts (-> models/), and pack them for the page (-> web/assets/; the header of
# tools/pack_assets.mjs lists the npm packages it needs). The woods' models and textures are built apart: tools/nature/build.sh.
set -e
cd "$(dirname "$0")"
for script in scene_desk scene_boulder scene_cart scene_reading scene_robot scene_humanoid scene_pour scene_twoarm scene_piano build_avatar; do
  blender -b --factory-startup -P "blender/$script.py" > /dev/null
done
node tools/pack_assets.mjs
