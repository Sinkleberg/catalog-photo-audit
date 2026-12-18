"""Original illustrated tabletop catalogue photography, with a printed proof tag."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


SIZE = (480, 380)
TAG = (158, 286)
CELL = 10
COLORS = (
    ("#16423b", "#dfe998", "#f2f0dc"), ("#7f352b", "#ffd49f", "#f2e4d3"),
    ("#272e67", "#b7bee8", "#e7e7f2"), ("#672a53", "#f5cede", "#f1e2e8"),
    ("#395328", "#e9cc69", "#eeead6"), ("#225266", "#cceefa", "#dfeaf0"),
)
FIRST = ("ALDER", "SABLE", "FIELD", "FORGE", "COVE", "MARROW", "STILLA", "NORTH")
SECOND = ("& ROOT", "MILL", "PANTRY", "& STEM", "TRADING", "CO.", "SUPPLY")
KINDS = ("OAT CRISPS", "CITRUS TEA", "CACAO NIBS", "ROASTED SEEDS", "BOTANICAL MIX", "SALTED OATS")


@lru_cache
def font(size, face="body"):
    names = {"body": "arial.ttf", "bold": "arialbd.ttf", "serif": "georgiab.ttf", "mono": "consola.ttf"}
    root = Path(os.environ.get("CATALOG_FONT_DIR", Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"))
    return ImageFont.truetype(str(root / names[face]), size)


def identity(family, variant):
    return 47000 + family * 4 + variant


def tag_cells(code):
    payload = code.to_bytes(2, "big")
    checksum = hashlib.blake2s(payload, digest_size=2, person=b"pack-v1").digest()
    bits = np.unpackbits(np.frombuffer(payload + checksum, dtype=np.uint8)).reshape(4, 8)
    border = np.zeros((6, 10), dtype=np.uint8)
    border[0] = 1
    border[-1, 1:-1:2] = 1
    border[:, 0] = 1
    border[:, -1] = (1, 1, 0, 1, 0, 1)
    border[1:-1, 1:-1] = bits
    return border


@lru_cache(maxsize=24)
def set_background(palette, light):
    w, h = SIZE
    rgb = bytes.fromhex(palette[1:])
    y, x = np.ogrid[:h, :w]
    spread = 18 * np.maximum(0, 1 - ((x - 168 - light * 14) ** 2 + (y - 95) ** 2) / 155000)
    floor = -7 * np.clip((y - 248) / 120, 0, 1)
    base = np.stack([np.broadcast_to(v + spread + floor, (h, w)) for v in rgb], axis=-1)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def company(family):
    return FIRST[family % len(FIRST)] + " " + SECOND[(family // len(FIRST)) % len(SECOND)]


def product(family, variant, view, seed, damage=None):
    rng = random.Random(seed)
    deep, accent, studio = COLORS[family % len(COLORS)]
    canvas = set_background(studio, seed % 5).copy().convert("RGBA")
    light = Image.new("RGBA", SIZE)
    d = ImageDraw.Draw(light)
    style = family % 3
    shift = (0, -44, 38)[view]
    x0, x1 = 103 + shift, 365 + shift
    y0, bottom = 31 + (9 if variant & 1 else 0), 331
    d.ellipse((x0 - 55, 307, x1 + 62, 356), fill=(35, 34, 27, 84))
    d.ellipse((x0, 302, x1 + 65, 337), fill=(22, 25, 23, 72))
    canvas.alpha_composite(light.filter(ImageFilter.GaussianBlur(14)))
    d = ImageDraw.Draw(canvas)
    if style == 0:
        d.polygon((x0, y0 + 12, x1 - 29, y0, x1, y0 + 46, x1 - 9, bottom - 11,
                   x1 - 34, bottom, x0 + 8, bottom - 4, x0 - 7, bottom - 27), fill=deep)
        d.polygon((x1 - 29, y0, x1, y0 + 46, x1 - 9, bottom - 11, x1 - 42, bottom - 13),
                  fill=(20, 33, 31, 145))
        d.line((x0 + 4, y0 + 19, x1 - 34, y0 + 11), fill=accent, width=2)
        d.line((x0 + 8, bottom - 14, x1 - 38, bottom - 16), fill=(255,255,255,48), width=3)
    elif style == 1:
        d.polygon((x0, y0 + 20, x1 - 30, y0 + 13, x1, y0 + 35, x1, bottom - 15, x1 - 31, bottom, x0, bottom), fill=deep)
        d.polygon((x1 - 30, y0 + 13, x1, y0 + 35, x1, bottom - 15, x1 - 31, bottom), fill=(28,38,39,172))
        d.polygon((x0, y0 + 20, x0 + 32, y0, x1 - 30, y0 + 13, x1 - 31, y0 + 31), fill=accent)
    else:
        d.rounded_rectangle((x0, y0 + 35, x1, bottom), radius=30, fill=deep)
        d.rectangle((x0 + 11, y0 + 7, x1 - 11, y0 + 45), fill=(36, 38, 38, 255))
        d.ellipse((x0 + 11, y0, x1 - 11, y0 + 25), fill=(80, 82, 77, 255))
        for x in range(x0 + 19, x1 - 10, 7):
            d.line((x, y0 + 18, x, y0 + 42), fill=(110, 110, 100, 255), width=1)
        d.line((x0 + 16, y0 + 76, x0 + 17, bottom - 46), fill=(255, 255, 255, 66), width=4)
    label = (x0 + 24, 89, x1 - 47, 258)
    d.rounded_rectangle(label, radius=(12 if style == 2 else 2), fill=accent)
    lx, ly = label[:2]
    d.text((lx + 11, ly + 13), company(family), font=font(14, "bold"), fill=deep)
    d.line((lx + 11, ly + 45, label[2] - 11, ly + 45), fill=deep, width=1)
    first, remainder = KINDS[family % len(KINDS)].split(" ", 1)
    d.text((lx + 11, ly + 52), first, font=font(22, "serif"), fill=deep)
    d.text((lx + 11, ly + 77), remainder, font=font(22, "serif"), fill=deep)
    mx, my = label[2] - 28, ly + 114
    for branch in range(8):
        rx, ry = rng.randrange(-20, 21), rng.randrange(-22, 19)
        d.line((mx, my + 17, mx + rx, my + ry), fill=deep, width=1)
        d.ellipse((mx + rx - 4, my + ry - 2, mx + rx + 4, my + ry + 3), outline=deep)
    d.text((lx + 11, ly + 122), f'{250 if variant & 1 == 0 else 500} g  /  {1 + (variant >> 1)} PACK',
           font=font(15, "mono"), fill=deep)
    code = identity(family, variant)
    # The control tag is deliberately visible. It represents a retail proof identifier, not a secret watermark.
    tx, ty = TAG
    d.rounded_rectangle((tx - 12, ty - 18, tx + 10 * CELL + 53, ty + 6 * CELL + 5),
                        radius=5, fill=(251, 247, 234, 255))
    d.text((tx + 1, ty - 16), f"PROOF {code}", font=font(12, "mono"), fill="#33392e")
    for r, values in enumerate(tag_cells(code)):
        for c, bit in enumerate(values):
            x, y = tx + c * CELL, ty + r * CELL
            d.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill="#132923" if bit else "#fbf7ea")
    d.text((tx + 105, ty + 18), "LOT", font=font(11, "mono"), fill="#394136")
    if damage == "damage":
        d.polygon((tx + 27, ty, tx + 49, ty + 5, tx + 46, ty + 56, tx + 17, ty + 53), fill="#a89985")
    canvas = canvas.convert("RGB")
    if damage == "crop":
        canvas = canvas.crop((18, 9, SIZE[0] - 18, 277))
    return canvas


def write_jpeg(image, path, quality, shrink=1):
    if shrink != 1:
        image = image.resize((round(image.width * shrink), round(image.height * shrink)), Image.Resampling.LANCZOS)
    image.save(path, "JPEG", quality=quality, optimize=False)
