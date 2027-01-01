"""The photographed surfaces: the ground, planks, concrete and sky the page draws (-> <out dir>), and the fabrics, woods
and printed page of the scenes' props (-> blender/textures).

Run:  python tools/nature/surfaces.py <work> <out dir>
"""
import os
import sys
import textwrap
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

PROPS = Path(__file__).resolve().parents[2] / "blender" / "textures"
# name: (Poly Haven surface, colour px, normal px)
WEB = {"litter": ("forrest_ground_01", 1024, 512), "grass": ("leafy_grass", 1024, None), "trail": ("grass_path_3", 1024, 512),
       "pebbles": ("ganges_river_pebbles", 1024, 512), "planks": ("weathered_planks", 768, 768),
       "concrete": ("rough_concrete", 512, 512)}
BLENDER = {"oak": ("oak_veneer_01", 768, 768), "wool": ("poly_wool_herringbone", 512, 512),
           "gingham": ("gingham_check", 768, 768), "walnut": ("walnut_veneer_02", 768, 512),
           "concrete": ("rough_concrete", 640, 512)}
STAIN = {"walnut": (0.66, 0.60, 0.54), "concrete": (0.68, 0.68, 0.68)}  # darkens the photo
CONCRETE_BUMPS = 0.35        # of the scan's relief: the pads are smoother than the wall it was taken from
EXPOSURE = 1 / 2.5           # of the sky photo
MOBY_DICK = (
    "Call me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, and "
    "nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of "
    "the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I find "
    "myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I find "
    "myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; and "
    "especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to "
    "prevent me from deliberately stepping into the street, and methodically knocking people’s hats off—then, I "
    "account it high time to get to sea as soon as I can. This is my substitute for pistol and ball. With a "
    "philosophical flourish Cato throws himself upon his sword; I quietly take to the ship. There is nothing "
    "surprising in this. If they but knew it, almost all men in their degree, some time or other, cherish very "
    "nearly the same feelings towards the ocean with me. There now is your insular city of the Manhattoes, belted "
    "round by wharves as Indian isles by coral reefs—commerce surrounds it with her surf. Right")  # the opening, public domain


def photo(work, surface, kind, px):
    return Image.open(work / "surfaces" / surface / f"{kind}.jpg").convert("RGB").resize((px, px), Image.LANCZOS)


def main(work, out):
    for name, (surface, px, normal_px) in WEB.items():
        photo(work, surface, "Diffuse", px).save(out / f"{name}.webp", quality=75, method=6)
        if normal_px:
            photo(work, surface, "nor_gl", normal_px).save(out / f"{name}_n.webp", quality=80, method=6)

    sky = cv2.imread(str(work / "sky.hdr"), -1)[:1024, :, ::-1].astype("f")  # the half above the horizon
    linear = (sky * EXPOSURE).clip(0, 1)
    srgb = np.where(linear < 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    Image.fromarray((srgb * 255).round().astype("u1")).save(out / "sky.webp", quality=82, method=6)

    for name, (surface, px, normal_px) in BLENDER.items():
        colour = photo(work, surface, "Diffuse", px)
        if name in STAIN:
            colour = Image.fromarray((np.asarray(colour) * STAIN[name]).round().astype("u1"))
        colour.save(PROPS / f"{name}.jpg", quality=88)
        normal = photo(work, surface, "nor_gl", normal_px)
        if name == "concrete":
            normal = Image.blend(Image.new("RGB", normal.size, (128, 128, 255)), normal, CONCRETE_BUMPS)
        normal.save(PROPS / f"{name}_n.jpg", quality=88)
    page = Image.new("RGB", (720, 1024), (238, 232, 216))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia.ttf", 23)
    for i, line in enumerate(textwrap.wrap(MOBY_DICK, 50)[:26]):
        ImageDraw.Draw(page).text((80, 90 + 32 * i), line, font=font, fill=(45, 42, 40))
    page.save(PROPS / "page.jpg", quality=85)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
