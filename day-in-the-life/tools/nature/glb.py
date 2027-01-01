"""A minimal writer for GLB models with WebP textures (EXT_texture_webp)."""
import io
import json
import struct

import numpy as np
from PIL import Image

COMPONENT = {"float32": 5126, "uint16": 5123, "uint32": 5125, "uint8": 5121}


class GLB:
    def __init__(self):
        self.bin = b""
        self.json = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                     "materials": [], "accessors": [], "bufferViews": [], "images": [], "textures": [],
                     "samplers": [{"magFilter": 9729, "minFilter": 9987}],
                     "extensionsUsed": ["EXT_texture_webp"], "extensionsRequired": ["EXT_texture_webp"]}

    def add(self, kind, item):
        self.json[kind].append(item)
        return len(self.json[kind]) - 1

    def view(self, data):
        self.bin += b"\0" * (-len(self.bin) % 4)
        at = len(self.bin)
        self.bin += data
        return self.add("bufferViews", {"buffer": 0, "byteOffset": at, "byteLength": len(data)})

    def accessor(self, values, kind):
        acc = {"bufferView": self.view(values.tobytes()), "componentType": COMPONENT[values.dtype.name],
               "count": len(values), "type": kind}
        if values.dtype == np.float32 and kind == "VEC3":
            acc.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        if values.dtype == np.uint8:
            acc["normalized"] = True
        return self.add("accessors", acc)

    def texture(self, image, quality):
        file = io.BytesIO()
        image.save(file, "WEBP", quality=quality, method=6, alpha_quality=20, exact=True)
        source = self.add("images", {"bufferView": self.view(file.getvalue()), "mimeType": "image/webp"})
        return {"index": self.add("textures", {"sampler": 0, "extensions": {"EXT_texture_webp": {"source": source}}})}

    def material(self, name, color, normal=None, roughness=0.9, cutout=False, quality=80):
        mat = {"name": name, "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": roughness}}
        mat["pbrMetallicRoughness"]["baseColorTexture"] = self.texture(color, quality)
        if normal:
            mat["normalTexture"] = self.texture(normal, quality)
        if cutout:
            mat.update(alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
        return self.add("materials", mat)

    def mesh(self, name, positions, normals, uvs, triangles, material, shade=None):
        """`shade`: a grey vertex colour, 0-1."""
        attributes = {"POSITION": self.accessor(positions.astype("f"), "VEC3"),
                      "NORMAL": self.accessor(normals.astype("f"), "VEC3"),
                      "TEXCOORD_0": self.accessor(uvs.astype("f"), "VEC2")}
        if shade is not None:
            rgba = np.c_[shade, shade, shade, np.ones_like(shade)].clip(0, 1)
            attributes["COLOR_0"] = self.accessor((rgba * 255).round().astype("u1"), "VEC4")
        indices = self.accessor(triangles.astype("u4").ravel(), "SCALAR")
        mesh = self.add("meshes", {"name": name, "primitives": [{"attributes": attributes, "indices": indices,
                                                                 "material": material}]})
        self.json["scenes"][0]["nodes"].append(self.add("nodes", {"name": name, "mesh": mesh}))

    def save(self, path):
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.json["buffers"] = [{"byteLength": len(self.bin)}]
        text = json.dumps(self.json).encode()
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(self.bin)))
            f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942) + self.bin)


def bleed(image):
    """Fill the transparent texels with their neighbours' colour, coarse to fine, so a cutout's edges don't darken in the
    texture's smaller copies."""
    a = np.asarray(image).astype("f") / 255
    pyramid = [np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])]
    while min(pyramid[-1].shape[:2]) > 1:
        p = pyramid[-1]
        pyramid.append((p[::2, ::2] + p[1::2, ::2] + p[::2, 1::2] + p[1::2, 1::2]) / 4)
    colour = pyramid[-1][..., :3] / np.maximum(pyramid[-1][..., 3:], 1e-6)
    for p in pyramid[-2::-1]:
        colour = p[..., :3] + colour.repeat(2, 0).repeat(2, 1) * (1 - p[..., 3:])
    return Image.fromarray((np.dstack([colour, a[..., 3]]).clip(0, 1) * 255).round().astype("u1"), "RGBA")
