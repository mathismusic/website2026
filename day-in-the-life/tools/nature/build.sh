#!/bin/sh
# Rebuild the woods' models and textures (web/assets/nature) and the props' textures (blender/textures) from Poly Haven's
# scans, downloaded into the folder given:  tools/nature/build.sh <work>
# Needs blender, node with the npm packages of tools/pack_assets.mjs, and Python with numpy, scipy, pillow, opencv-python, pygltflib.
set -e
work=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$(dirname "$0")"
out=../../web/assets/nature
python fetch.py "$work"
bake() { blender -b "$work/models/$1/$1_1k.blend" -P bake_tree.py -- "$2" "$work/$3" "$4" "$5" "$6" "$7" "$8" < /dev/null; }
bake fir_tree_01 fir_tree_01_a_LOD1 firA trunk 150 900 2048 1.5
bake fir_tree_01 fir_tree_01_b_LOD1 firB trunk 120 800 2048 1.5
bake pine_tree_01 pine_tree_01_a_LOD1 pineA trunk 150 1200 2048 1.5
bake tree_small_02 tree_small_02_LOD0 leafS trunk 130 1200 2048 1.0
bake jacaranda_tree jacaranda_tree_LOD1 leafL trunk 190 2200 2048 6
bake fir_sapling_medium fir_sapling_medium_a_LOD2 sapa trunkless 110 1500 1024 0.9
bake fir_sapling_medium fir_sapling_medium_c_LOD2 sapc trunkless 110 1500 1024 0.9
python trees.py "$work" "$out"
python plants.py "$work" "$out"
python surfaces.py "$work" "$out"
