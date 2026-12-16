"""Builds data_examples/training/yeast/levures/: synthetic brightfield images of budding
yeast (Saccharomyces cerevisiae), with their masks, to try a 2D U-Net.

Each image holds 15 to 60 cells, round or slightly oval, alone or in small
clumps where they touch, many of them with a bud (a smaller cell growing on
the edge of the mother). As in brightfield slightly out of focus, a cell has
a dark rim, a bright halo just outside it, a light inside and often a
vacuole (a round, smoother area). The background is gray, with uneven
lighting and noise. Debris (small dark irregular grains) and air bubbles
(bright rings, larger than the cells and with a clear centre) are scattered
around: they are not in the mask, the network has to tell them apart.

    uv run data_examples/make_levures.py [count] [folder] [seed] [classes]

imgs/yeast_NN.png: 512 x 512, 8-bit gray.
masks/yeast_NN_mask.png: 0 / 255, the cells (buds included).

With "classes" the masks hold 2 classes instead: 1 = cell, 2 = bud
(0 = background; debris and bubbles are still background). data_examples/
levures_classes is made with
    10 data_examples/training/yeast/levures_classes 2026 classes
(the same images as levures).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

S = 512
OUT = Path(__file__).resolve().parent / "training" / "yeast" / "levures"
CELL, BUD = 1, 2


def smooth_noise(rng, shape, scale):
    """Noise with features of about `scale` px, in 0..1."""
    small = rng.random((max(shape[0] // scale, 2), max(shape[1] // scale, 2)))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, np.float32) / 255


def ellipse_q(x, y, a, b, t, box):
    """Normalized radius of the ellipse (centre x, y, half axes a, b, angle t)
    over the window box = (y0, y1, x0, x1): < 1 inside, 1 on the edge."""
    y0, y1, x0, x1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - x, yy - y
    return np.sqrt(((dx * np.cos(t) + dy * np.sin(t)) / a) ** 2 + ((-dx * np.sin(t) + dy * np.cos(t)) / b) ** 2)


def window(x, y, r):
    return max(int(y - r), 0), min(int(y + r) + 1, S), max(int(x - r), 0), min(int(x + r) + 1, S)


def draw_cell(rng, delta, mask, x, y, a, b, t, label):
    """Adds the look of one cell to `delta` (a change of gray level) and its
    label to `mask`. Returns False when it would cover another cell too much."""
    box = window(x, y, 1.4 * a + 3)
    y0, y1, x0, x1 = box
    if y0 >= y1 or x0 >= x1:
        return False
    q = ellipse_q(x, y, a, b, t, box)
    inside = q < 1
    if not inside.any():
        return False
    m = mask[y0:y1, x0:x1]
    if label == CELL and (m[inside] > 0).mean() > 0.08:   # cells touch, they hardly overlap
        return False
    d = np.zeros_like(q, np.float32)
    d += np.where(inside, rng.uniform(4, 14), 0)                           # light inside
    d -= 55 * np.exp(-((q - 0.93) / 0.07) ** 2)                            # dark rim (the wall)
    d += 22 * np.exp(-((q - 1.12) / 0.08) ** 2)                            # bright halo outside
    if label == CELL and rng.random() < 0.7:                               # vacuole
        vx, vy = x + rng.normal(0, 0.2 * a), y + rng.normal(0, 0.2 * b)
        vr = rng.uniform(0.3, 0.5) * min(a, b)
        qv = ellipse_q(vx, vy, vr, vr * rng.uniform(0.85, 1), t, box)
        d += np.where(qv < 1, rng.uniform(-14, -6), 0) - 10 * np.exp(-((qv - 1) / 0.12) ** 2)
    d += np.where(inside, 10 * (smooth_noise(rng, q.shape, 3) - 0.5), 0)   # granular cytoplasm
    delta[y0:y1, x0:x1] += d
    # a bud lies over its mother: it takes the pixels where they meet
    m[inside & ((m == 0) | (label == BUD))] = label
    return True


def yeast(rng, delta, mask, x, y):
    """A cell, perhaps with a bud. Returns its centre and size, or None."""
    r = rng.uniform(11, 18)
    a, b = r * rng.uniform(1.0, 1.18), r
    t = rng.uniform(0, np.pi)
    if not draw_cell(rng, delta, mask, x, y, a, b, t, CELL):
        return None
    if rng.random() < 0.55:
        ang = rng.uniform(0, 2 * np.pi)
        rb = r * rng.uniform(0.3, 0.75)
        # on the mother's edge, a little inside it: the neck
        bx, by = x + (r + 0.75 * rb) * np.cos(ang), y + (r + 0.75 * rb) * np.sin(ang)
        draw_cell(rng, delta, mask, bx, by, rb * rng.uniform(1.0, 1.15), rb, ang, BUD)
    return x, y, r


def debris(rng, delta):
    x, y = rng.uniform(0, S, 2)
    r = rng.uniform(2, 6)
    box = window(x, y, r * 1.6 + 2)
    y0, y1, x0, x1 = box
    q = ellipse_q(x, y, r, r * rng.uniform(0.4, 1), rng.uniform(0, np.pi), box)
    q = q * (0.8 + 0.5 * smooth_noise(rng, q.shape, 2))   # irregular outline
    delta[y0:y1, x0:x1] -= np.where(q < 1, rng.uniform(25, 60), 0)


def bubble(rng, delta):
    x, y = rng.uniform(0, S, 2)
    r = rng.uniform(25, 45)
    box = window(x, y, 1.3 * r)
    y0, y1, x0, x1 = box
    q = ellipse_q(x, y, r, r, 0, box)
    delta[y0:y1, x0:x1] += 30 * np.exp(-((q - 0.97) / 0.04) ** 2) - 25 * np.exp(-((q - 1.06) / 0.05) ** 2)


def make(rng):
    # gray background: uneven lighting (a vignette and a slope)
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.25 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.04) * (xx - 0.5)
    base = rng.uniform(130, 170) * light * (0.96 + 0.08 * smooth_noise(rng, (S, S), 64))
    delta = np.zeros((S, S), np.float32)
    mask = np.zeros((S, S), np.uint8)
    n, placed, tries = rng.integers(15, 61), [], 0
    while len(placed) < n and tries < 20 * n:
        tries += 1
        if placed and rng.random() < 0.45:
            # a clump: next to a cell already there
            px, py, pr = placed[rng.integers(len(placed))]
            ang = rng.uniform(0, 2 * np.pi)
            dist = pr + rng.uniform(12, 20)
            x, y = px + dist * np.cos(ang), py + dist * np.sin(ang)
        else:
            x, y = rng.uniform(-5, S + 5, 2)   # may leave the image a bit
        c = yeast(rng, delta, mask, x, y)
        if c:
            placed.append(c)
    for _ in range(rng.integers(5, 25)):
        debris(rng, delta)
    for _ in range(rng.integers(0, 3)):
        bubble(rng, delta)
    img = (base + delta).clip(0, 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), mask


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
    classes = len(sys.argv) > 4 and sys.argv[4] == "classes"
    rng = np.random.default_rng(seed)
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for k in range(1, count + 1):
        img, mask = make(rng)
        Image.fromarray(img, "L").save(out / "imgs" / f"yeast_{k:02d}.png")
        m = mask if classes else (mask > 0).astype(np.uint8) * 255
        Image.fromarray(m, "L").save(out / "masks" / f"yeast_{k:02d}_mask.png")
    print(f"{count} images in {out}")


if __name__ == "__main__":
    main()
