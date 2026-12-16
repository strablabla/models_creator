"""Builds data_examples/training/yeast/yeast_classes_10imgs_training/: synthetic brightfield
images of budding yeast as in make_levures.py, but with cells that partly
overlap, and masks of 6 classes that keep them apart:

    1, 2, 3   the cells: two cells that touch or overlap never have the same
              class, so each one can be found again (connected components of
              each class);
    4, 5, 6   the buds, the same way among the buds;
    0         the background (debris and air bubbles included).

Where two objects overlap, the one on top takes the pixels: a bud is on top
of its mother, a cell put later on top of the ones before. In the image the
cell on top hides the one under it a little (its rim shows faintly through).

The classes are given as a coloring: each new object takes, at random, one
of the 3 classes that no object within 3 px has; when all 3 are taken the
cell is not put there (a bud is left out).

    uv run data_examples/make_levures_6classes.py [count] [folder] [seed] [overlap] [confluent=F]

imgs/yeast_NN.png: 512 x 512, 8-bit gray.
masks/yeast_NN_mask.png: the classes 0..6.

With `overlap` the classes overlap: each object keeps its whole shape, also
where another one lies over it, and the mask holds one bit per class (class
k: bit k - 1, so 9 = classes 1 and 4: a bud over its mother); classes.json
says so, and gives the classes their names. Two objects of the same class
still never touch, now over their whole shapes.

With `confluent=F` a share F of the images (drawn at random) is confluent:
300 to 500 cells, almost all in clumps, covering some 70-85 % of the image
(the others as before, 15 to 50 cells). Without it the images are the same
as before for the same seed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation

from make_levures import S, bubble, debris, ellipse_q, smooth_noise, window

OUT = Path(__file__).resolve().parent / "training" / "yeast" / "yeast_classes_10imgs_training"
OUT_OVERLAP = Path(__file__).resolve().parent / "training" / "yeast" / "yeast_overlap_10imgs_training"
NAMES = ["Cell A", "Cell B", "Cell C", "Bud A", "Bud B", "Bud C"]
COLORS = ["#ff2d55", "#00e0ff", "#ffd23f", "#3ccf91", "#b36bff", "#ff8a00"]
CELLS, BUDS = (1, 2, 3), (4, 5, 6)
GAP = 3            # objects closer than this (px) count as neighbors
MAX_COVER = 0.35   # a cell may hide at most this share of another one, or have it hidden


def shape(x, y, a, b, t):
    """Window and normalized radius of an ellipse (see ellipse_q)."""
    box = window(x, y, 1.4 * a + 3)
    y0, y1, x0, x1 = box
    if y0 >= y1 or x0 >= x1:
        return None
    q = ellipse_q(x, y, a, b, t, box)
    return (box, q) if (q < 1).any() else None


def free_class(rng, inst, cls, box, inside, choices, own=0, bits=None):
    """A class among `choices` that no neighbor (an object within GAP px,
    other than `own`) has, at random; None when they are all taken. With
    `bits` (overlapping classes) the neighbors are seen over their whole shapes."""
    y0, y1, x0, x1 = box
    near = binary_dilation(inside, iterations=GAP)
    if bits is not None:
        have = int(np.bitwise_or.reduce(bits[y0:y1, x0:x1][near], initial=0))
        free = [c for c in choices if not have & (1 << (c - 1))]
        return int(rng.choice(free)) if free else None
    ids = np.unique(inst[y0:y1, x0:x1][near])
    taken = {int(c) for c in np.unique(cls[y0:y1, x0:x1][near & np.isin(inst[y0:y1, x0:x1], ids[(ids > 0) & (ids != own)])])}
    free = [c for c in choices if c not in taken]
    return int(rng.choice(free)) if free else None


def paint(rng, delta, box, q, a, b, x, y, t, vacuole):
    """The look of one cell, in front of what is already there."""
    y0, y1, x0, x1 = box
    inside = q < 1
    # in front: what lies under it shows faintly through
    delta[y0:y1, x0:x1][inside] *= 0.35
    d = np.zeros_like(q, np.float32)
    d += np.where(inside, rng.uniform(4, 14), 0)                           # light inside
    d -= 55 * np.exp(-((q - 0.93) / 0.07) ** 2)                            # dark rim (the wall)
    d += 22 * np.exp(-((q - 1.12) / 0.08) ** 2) * (q >= 1)                 # bright halo outside
    if vacuole:
        vx, vy = x + rng.normal(0, 0.2 * a), y + rng.normal(0, 0.2 * b)
        vr = rng.uniform(0.3, 0.5) * min(a, b)
        qv = ellipse_q(vx, vy, vr, vr * rng.uniform(0.85, 1), t, box)
        d += np.where(qv < 1, rng.uniform(-14, -6), 0) - 10 * np.exp(-((qv - 1) / 0.12) ** 2)
    d += np.where(inside, 10 * (smooth_noise(rng, q.shape, 3) - 0.5), 0)   # granular cytoplasm
    delta[y0:y1, x0:x1] += d


def place(rng, delta, inst, cls, n_id, x, y, a, b, t, choices, mother=0, bits=None):
    """Puts an object (a cell, or a bud of `mother`) if it does not hide too
    much of another and a class is free; returns its id, or 0."""
    s = shape(x, y, a, b, t)
    if s is None:
        return 0
    box, q = s
    y0, y1, x0, x1 = box
    inside = q < 1
    under = inst[y0:y1, x0:x1][inside]
    if mother == 0:
        if (under > 0).mean() > MAX_COVER:
            return 0
        for i, n in zip(*np.unique(under[under > 0], return_counts=True)):
            if n > MAX_COVER * (inst == i).sum():
                return 0
    c = free_class(rng, inst, cls, box, inside, choices, bits=bits)
    if c is None:
        return 0
    paint(rng, delta, box, q, a, b, x, y, t, vacuole=mother == 0 and rng.random() < 0.7)
    inst[y0:y1, x0:x1][inside] = n_id
    cls[y0:y1, x0:x1][inside] = c
    if bits is not None:
        bits[y0:y1, x0:x1][inside] |= np.uint8(1 << (c - 1))
    return n_id


def make(rng, overlap=False, dense=False):
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.25 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.04) * (xx - 0.5)
    base = rng.uniform(130, 170) * light * (0.96 + 0.08 * smooth_noise(rng, (S, S), 64))
    delta = np.zeros((S, S), np.float32)
    inst = np.zeros((S, S), np.int32)   # one number per object
    cls = np.zeros((S, S), np.uint8)
    bits = np.zeros((S, S), np.uint8) if overlap else None
    # confluent: many more cells, nearly all against those already there
    n, placed, tries, n_id = rng.integers(300, 501) if dense else rng.integers(15, 51), [], 0, 0
    clump, max_tries = (0.9, 40) if dense else (0.6, 30)
    while len(placed) < n and tries < max_tries * n:
        tries += 1
        r = rng.uniform(11, 18)
        if placed and rng.random() < clump:
            # a clump: next to a cell already there, often over its edge
            px, py, pr = placed[rng.integers(len(placed))]
            ang = rng.uniform(0, 2 * np.pi)
            dist = pr + r * rng.uniform(0.35, 1.15)
            x, y = px + dist * np.cos(ang), py + dist * np.sin(ang)
        else:
            x, y = rng.uniform(-5, S + 5, 2)   # may leave the image a bit
        a, t = r * rng.uniform(1.0, 1.18), rng.uniform(0, np.pi)
        cell = place(rng, delta, inst, cls, n_id + 1, x, y, a, r, t, CELLS, bits=bits)
        if not cell:
            continue
        n_id += 1
        placed.append((x, y, r))
        if rng.random() < 0.55:
            ang = rng.uniform(0, 2 * np.pi)
            rb = r * rng.uniform(0.3, 0.75)
            bx, by = x + (r + 0.75 * rb) * np.cos(ang), y + (r + 0.75 * rb) * np.sin(ang)
            if place(rng, delta, inst, cls, n_id + 1, bx, by, rb * rng.uniform(1.0, 1.15), rb, ang, BUDS, mother=cell, bits=bits):
                n_id += 1
    for _ in range(rng.integers(5, 25)):
        debris(rng, delta)
    for _ in range(rng.integers(0, 3)):
        bubble(rng, delta)
    img = (base + delta).clip(0, 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), bits if overlap else cls, inst


def main():
    overlap = "overlap" in sys.argv[1:]
    conf = [float(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("confluent=")]
    share = conf[0] if conf else 0.0
    args = [a for a in sys.argv[1:] if a != "overlap" and not a.startswith("confluent=")]
    count = int(args[0]) if len(args) > 0 else 10
    out = Path(args[1]) if len(args) > 1 else OUT_OVERLAP if overlap else OUT
    seed = int(args[2]) if len(args) > 2 else 2026
    rng = np.random.default_rng(seed)
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(count)))  # yeast_001… from 100 images on, so that they sort
    dense_ones = []
    for k in range(1, count + 1):
        dense = share > 0 and rng.random() < share  # no draw without the option: same images as before
        img, cls, _ = make(rng, overlap, dense)
        Image.fromarray(img, "L").save(out / "imgs" / f"yeast_{k:0{width}d}.png")
        Image.fromarray(cls, "L").save(out / "masks" / f"yeast_{k:0{width}d}_mask.png")
        if dense:
            dense_ones.append(k)
    if share > 0:
        print(f"confluent: {len(dense_ones)} images ({', '.join(map(str, dense_ones))})")
    if overlap:
        classes = [{"name": n, "color": c} for n, c in zip(NAMES, COLORS)]
        (out / "classes.json").write_text(json.dumps({"overlap": True, "classes": classes}, indent=1), encoding="utf-8")
    print(f"{count} images in {out}")


if __name__ == "__main__":
    main()
