"""Download the scans the woods are built from, from Poly Haven (polyhaven.com, all CC0), at 1k, into <work>.

Run:  python tools/nature/fetch.py <work>      (~1.1 GB; run it again to resume)
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

TREES = ["fir_tree_01", "pine_tree_01", "tree_small_02", "jacaranda_tree", "fir_sapling_medium"]
PLANTS = ["fern_02", "shrub_02", "rock_moss_set_02"]
SURFACES = ["forrest_ground_01", "leafy_grass", "grass_path_3", "ganges_river_pebbles", "weathered_planks",
            "rough_concrete", "oak_veneer_01", "poly_wool_herringbone", "gingham_check", "walnut_veneer_02"]
SKY = "kloofendal_48d_partly_cloudy_puresky"
AGENT = "day-in-the-life-site"


def listing(asset):
    request = urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers={"User-Agent": AGENT})
    return json.loads(urllib.request.urlopen(request).read())


def save(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        subprocess.run(["curl", "-fsSL", "-A", AGENT, "--retry", "5", "--retry-all-errors", "-C", "-", "-o", part, url], check=True)
        part.rename(path)


def main(work):
    for kind, assets in (("blend", TREES), ("gltf", PLANTS)):
        for asset in assets:
            maps = listing(asset)
            model = maps[kind]["1k"][kind]
            save(model["url"], work / "models" / asset / model["url"].split("/")[-1])
            for path, part in model["include"].items():
                save(part["url"], work / "models" / asset / path)
            if kind == "gltf" and "Alpha" in maps:  # the glTF leaves its leaves' outlines out
                save(maps["Alpha"]["1k"]["png"]["url"], work / "models" / asset / "alpha.png")
    for asset in SURFACES:
        maps = listing(asset)
        for name in ("Diffuse", "nor_gl"):
            save(maps[name]["1k"]["jpg"]["url"], work / "surfaces" / asset / f"{name}.jpg")
    save(listing(SKY)["hdri"]["4k"]["hdr"]["url"], work / "sky.hdr")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
