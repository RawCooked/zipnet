"""Synthetic numbered dots for training network no. 2 (the number reader).

Each sample is a crop centred on a cell, like the ones zipnet/vision.py cuts from a screenshot: a dark disc
with a light number, drawn with a random font, size, offset, blur, colours and background.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

MAX_NUMBER = 40
CROP = 32                         # network input is CROP x CROP grey
CROP_FRAC = 0.72                  # the vision crop is CROP_FRAC * cell side


def font_files() -> list[str]:
    pats = ["/usr/share/fonts/truetype/dejavu/DejaVuSans*.ttf", "/usr/share/fonts/truetype/liberation/*Sans*.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans*.ttf", "/usr/share/fonts/truetype/msttcorefonts/*.ttf",
            "/usr/share/fonts/truetype/crosextra/*.ttf", "/usr/share/fonts/truetype/ubuntu/*.ttf",
            "/usr/share/fonts/opentype/urw-base35/*.otf", "/usr/share/fonts/truetype/noto/NotoSans-*.ttf"]
    skip = ("webdings", "wingding", "marlett", "symbol", "dingbat", "d050000l", "z003", "extralight")
    out = sorted({f for p in pats for f in glob.glob(p) if not any(s in os.path.basename(f).lower() for s in skip)})
    return out


def render(number: int, rng: np.random.Generator, fonts: list[str], big: int = 96) -> np.ndarray:
    """One CROP x CROP grey crop (float32, 0..1) of a dot showing `number`."""
    bg = tuple(int(v) for v in rng.integers(170, 256, 3))
    if rng.random() < 0.3:                                    # the path may pass under the dot
        bg = tuple(int(v) for v in rng.integers(40, 256, 3))
    img = Image.new("RGB", (big, big), bg)
    d = ImageDraw.Draw(img)
    disc = tuple(int(v) for v in rng.integers(0, 80, 3))
    r = big * rng.uniform(0.36, 0.47)
    cx, cy = big / 2 + rng.normal(0, big * 0.03, 2)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=disc)
    text = str(number)
    size = int(big * rng.uniform(0.36, 0.52) * (0.85 if len(text) > 1 else 1.0))
    font = ImageFont.truetype(fonts[rng.integers(len(fonts))], size)
    ink = tuple(int(v) for v in rng.integers(200, 256, 3))
    l, t, rr, b = d.textbbox((0, 0), text, font=font)
    tw, th = rr - l, b - t
    if tw > 1.7 * r:                                          # keep wide numbers inside the disc
        size = int(size * 1.7 * r / tw)
        font = ImageFont.truetype(fonts[rng.integers(len(fonts))], max(size, 8))
        l, t, rr, b = d.textbbox((0, 0), text, font=font)
        tw, th = rr - l, b - t
    ox, oy = rng.normal(0, big * 0.02, 2)
    d.text((cx - tw / 2 - l + ox, cy - th / 2 - t + oy), text, font=font, fill=ink)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.6)))
    # neighbouring cell borders / grid lines leak into the crop edges
    if rng.random() < 0.3:
        d = ImageDraw.Draw(img)
        e = int(rng.integers(0, 6))
        d.rectangle([0, 0, big, e], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
    g = img.convert("L").resize((CROP, CROP), [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX][rng.integers(4)])
    a = np.asarray(g, np.float32) / 255
    a = a + rng.normal(0, rng.uniform(0, 0.04), a.shape)
    return np.clip(a, 0, 1).astype(np.float32)


def normalise(a: np.ndarray) -> np.ndarray:
    """Per-crop contrast normalisation, applied the same way in training and in vision."""
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - lo) / max(hi - lo, 1e-3), 0, 1) - 0.5
