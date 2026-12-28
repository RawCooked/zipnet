"""The bot's eyes: from a screenshot (pixels only) to a puzzle.

1. Board: the largest light region that does not touch the screenshot edge and holds a grid.
2. Grid size: the largest n whose n - 1 evenly spaced grid lines are all visible (grey line or wall).
3. Walls: thick dark pixels along each inner cell border.
4. Dots: a dark ring around the cell centre.
5. Numbers: network no. 2 (models/digits.onnx) reads a crop of every dot.
6. Consistency: the numbers must be exactly 1..K, each once. Otherwise VisionError, never a silent guess.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy import ndimage

from .digits import CROP, CROP_FRAC, MAX_NUMBER, normalise
from .puzzle import ROOT, Puzzle

DIGITS = ROOT / "models" / "digits.onnx"


class VisionError(Exception):
    pass


@dataclass
class Geometry:
    x0: float
    y0: float
    cs: float            # cell side in pixels
    rows: int
    cols: int

    def center(self, i: int) -> tuple[float, float]:
        r, c = divmod(i, self.cols)
        return self.x0 + (c + 0.5) * self.cs, self.y0 + (r + 0.5) * self.cs


@dataclass
class Reading:
    puzzle: Puzzle
    geom: Geometry
    confidence: float    # lowest softmax probability among the numbers read
    numbers: dict        # cell -> (number, probability)


def to_array(png_or_array) -> np.ndarray:
    if isinstance(png_or_array, np.ndarray):
        return png_or_array[..., :3].astype(np.float32)
    import io
    return np.asarray(Image.open(io.BytesIO(png_or_array)).convert("RGB"), np.float32)


def find_board(img: np.ndarray) -> Geometry:
    bright = img.min(axis=2)
    light = bright > 200
    lab, n = ndimage.label(light)
    if n == 0:
        raise VisionError("no light board region in the screenshot")
    sizes = ndimage.sum(light, lab, range(1, n + 1))
    # The page background is light too: try light regions from the largest down, skip the ones that touch the
    # screenshot edge (the background), and keep the first one that holds an evenly spaced grid.
    problems = []
    for k in np.argsort(sizes)[::-1][:6] + 1:
        ys, xs = np.nonzero(lab == k)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        W, H = x1 - x0, y1 - y0
        if W < 80 or H < 80:
            break
        if x0 == 0 or y0 == 0 or x1 == img.shape[1] or y1 == img.shape[0]:
            problems.append("a light region touches the screenshot edge (background, or a board cut off: enlarge the window)")
            continue
        if not 0.8 < W / H < 1.25:
            continue
        try:
            return _grid(img, x0, y0, W, H)
        except VisionError as e:
            problems.append(str(e))
    raise VisionError("no board found: " + ("; ".join(problems) or "no large light region"))


def _grid(img, x0, y0, W, H) -> Geometry:
    sub = img[y0:y0 + H, x0:x0 + W]
    m = sub.mean(axis=2)
    sat = sub.max(axis=2) - sub.min(axis=2)
    # A grid line shows either its thin grey colour or, where a wall sits on it, dark wall pixels.
    on_line = ((m > 200) & (m < 236) & (sat < 40)) | (m < 110)
    cols = _count(on_line[int(0.02 * H):int(0.98 * H)].mean(axis=0), W)
    rows = _count(on_line[:, int(0.02 * W):int(0.98 * W)].mean(axis=1), H)
    cs = W / cols
    if abs(H / rows - cs) > 0.06 * cs:
        raise VisionError(f"cells are not square ({W / cols:.1f} x {H / rows:.1f} px)")
    return Geometry(float(x0), float(y0), float(cs), rows, cols)


def _count(profile: np.ndarray, length: int, lo: int = 4, hi: int = 12, need: float = 0.6) -> int:
    """Number of cells along one side: the largest n for which all n - 1 evenly spaced inner lines are there.
    A stray peak (say the anti-aliased edge of a wall) cannot add a cell, because the other lines of that n
    would be missing; testing large n first stops n/2 from winning when n fits."""
    for n in range(hi, lo - 1, -1):
        ev = []
        for k in range(1, n):
            x = int(round(k * length / n))
            ev.append(profile[max(0, x - 2):x + 3].max())
        if min(ev) > need:
            return n
    raise VisionError("no evenly spaced grid lines found")


def _dark(img, xs, ys, thr=110):
    xs = np.clip(np.round(xs).astype(int), 0, img.shape[1] - 1)
    ys = np.clip(np.round(ys).astype(int), 0, img.shape[0] - 1)
    return img[ys, xs].mean(axis=-1) < thr


@lru_cache(maxsize=2)
def _digit_session(path: str):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def read_numbers(img: np.ndarray, geom: Geometry, cells: list[int], path: str = str(DIGITS)):
    grey = img.mean(axis=2)
    side = CROP_FRAC * geom.cs
    crops = []
    for i in cells:
        cx, cy = geom.center(i)
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        s = int(round(side))
        c = grey[max(0, y0):y0 + s, max(0, x0):x0 + s]
        a = np.asarray(Image.fromarray(c.astype(np.uint8)).resize((CROP, CROP), Image.BILINEAR), np.float32) / 255
        crops.append(normalise(a))
    if not crops:
        return [], []
    x = np.stack(crops)[:, None].astype(np.float32)
    logits = _digit_session(path).run(None, {"x": x})[0]
    e = np.exp(logits - logits.max(1, keepdims=True))
    pr = e / e.sum(1, keepdims=True)
    return (pr.argmax(1) + 1).tolist(), pr.max(1).tolist()


def read(png_or_array, digits_path: str = str(DIGITS)) -> Reading:
    img = to_array(png_or_array)
    g = find_board(img)
    R, C, cs = g.rows, g.cols, g.cs
    t = np.linspace(0.3, 0.7, 9)
    wr, wd = set(), set()
    for r in range(R):
        for c in range(C):
            i = r * C + c
            if c < C - 1:
                x = g.x0 + (c + 1) * cs
                ys = g.y0 + (r + t) * cs
                hit = np.mean([_dark(img, np.full_like(ys, x + dx), ys) for dx in (-1, 0, 1)], axis=0)
                if (hit > 0.5).mean() > 0.7:
                    wr.add(i)
            if r < R - 1:
                y = g.y0 + (r + 1) * cs
                xs = g.x0 + (c + t) * cs
                hit = np.mean([_dark(img, xs, np.full_like(xs, y + dy)) for dy in (-1, 0, 1)], axis=0)
                if (hit > 0.5).mean() > 0.7:
                    wd.add(i)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    dots_at = []
    for i in range(R * C):
        cx, cy = g.center(i)
        ring = _dark(img, cx + 0.25 * cs * np.cos(ang), cy + 0.25 * cs * np.sin(ang))
        if ring.mean() > 0.75:
            dots_at.append(i)
    if len(dots_at) < 2:
        raise VisionError(f"found {len(dots_at)} numbered dots, need at least 2")
    nums, prob = read_numbers(img, g, dots_at, digits_path)
    got = sorted(nums)
    K = len(nums)
    if got != list(range(1, K + 1)):
        detail = ", ".join(f"cell {i}: {v} ({p:.2f})" for i, v, p in zip(dots_at, nums, prob))
        raise VisionError(f"numbers read are not 1..{K} without gaps or repeats: {detail}")
    if K > MAX_NUMBER:
        raise VisionError(f"more than {MAX_NUMBER} numbers")
    dots = [0] * (R * C)
    for i, v in zip(dots_at, nums):
        dots[i] = v
    p = Puzzle(R, C, dots, frozenset(wr), frozenset(wd))
    return Reading(p, g, float(min(prob)), {i: (v, q) for i, v, q in zip(dots_at, nums, prob)})


def filled(png_or_array, geom: Geometry, dots) -> tuple[bool, list[int]]:
    """Pixel check after playing: every cell shows the coloured path (around the dot for numbered cells).
    Returns (all filled, cells that look empty)."""
    img = to_array(png_or_array)
    sat = img.max(axis=2) - img.min(axis=2)
    empty = []
    for i in range(geom.rows * geom.cols):
        cx, cy = geom.center(i)
        if dots[i]:
            pts = [(cx + dx * 0.4 * geom.cs, cy + dy * 0.4 * geom.cs) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        else:
            pts = [(cx, cy)]
        ok = any(sat[int(round(y)), int(round(x))] > 60 for x, y in pts)
        if not ok:
            empty.append(i)
    return not empty, empty
