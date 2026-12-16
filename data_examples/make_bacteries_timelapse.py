"""Builds data_examples/training/bacteries_timelapse/: a synthetic phase contrast
timelapse of rod-shaped bacteria (Escherichia coli) growing on an agarose
pad with rich medium (LB, 37 °C), one image every 3 minutes, from 3 cells
until they cover 85 % of the field (confluence).

The cells follow a simple model of E. coli growth:

- A cell is a rod of constant width (about 1 µm) that grows in length only,
  exponentially, doubling in about 20 min (each cell its own rate, ±10 %).
- It divides in the middle once it has added about 2 µm to its length at
  birth (the "adder": a cell born at 2 µm divides at about 4 µm), each
  daughter getting half of it (±4 %). Over the last fifth of the cycle a
  septum pinches the cell in its middle.
- The rods lie in a plane and push each other as they grow, as on an
  agarose pad: they slide and turn, so that the colony forms domains of
  cells aligned with each other. The daughters of a division start with a
  slight bend between them.

From 3 cells, confluence comes after about 7 generations, a little over
2 hours.

    uv run data_examples/make_bacteries_timelapse.py [folder] [seed] [minutes] [every]

minutes: the length of the timelapse, or "confluence" (the default) to stop
at the first image where the cells cover 85 % of the field. every: minutes
between images (3 by default).

imgs/frame_NN.png: 512 x 512, 8-bit gray, frame NN at t = NN x every min.
masks/frame_NN_mask.png: 0 / 255, the cells. Where two cells touch, a line
of background is left between them, so that each cell stays apart.
ids/frame_NN_ids.png: 16-bit, the number of each cell, for tracking ground
truth (a cell keeps its number until it divides).
lineage.csv: each cell, its mother, the time it was born and the time it
divided.
timelapse.gif: the sequence, with the time, to look at it.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 512
UM = 0.065                      # µm per pixel (100x objective)
DOUBLING = 20.0                 # min, LB at 37 °C
ADDED = 2.0                     # µm added to the length between birth and division
WIDTH = 0.95                    # µm
CONFLUENT = 0.85                # part of the field covered by cells: confluence
OUT = Path(__file__).resolve().parent / "training" / "bacteries_timelapse"


def smooth_noise(rng, shape, scale):
    small = rng.random((max(shape[0] // scale, 2), max(shape[1] // scale, 2)))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, np.float32) / 255


class Rod:
    """A cell: centre (x, y), angle th, length tip to tip `length` (px),
    half width r (px)."""

    def __init__(self, rng, ident, x, y, th, length, r, mother=None, born=None):
        self.id, self.x, self.y, self.th, self.length, self.r = ident, x, y, th, length, r
        self.mother, self.born = mother, born
        self.birth_length = length
        self.added = ADDED / UM * rng.uniform(0.9, 1.1)
        self.k = math.log(2) / (DOUBLING * rng.uniform(0.9, 1.1))
        self.shade = rng.uniform(-6, 6)

    @property
    def axis(self):
        """Half length of the axis between the centres of the two caps."""
        return max(self.length / 2 - self.r, 0.0)

    @property
    def pinch(self):
        """How far the septum has closed, 0 to 1."""
        f = (self.length - self.birth_length) / self.added
        return float(np.clip((f - 0.8) / 0.2, 0, 1))


def step(rng, cells, dt, t, new_id, log):
    born = []
    for c in cells:
        c.length *= math.exp(c.k * dt)
        if c.length - c.birth_length >= c.added:
            # division in the middle: two daughters, end to end
            f = 0.5 * rng.uniform(0.96, 1.04)
            ux, uy = math.cos(c.th), math.sin(c.th)
            l1, l2 = c.length * f, c.length * (1 - f)
            for sign, ln in ((-1, l1), (1, l2)):
                off = sign * (c.length / 2 - ln / 2)
                d = Rod(rng, new_id[0], c.x + off * ux, c.y + off * uy,
                        c.th + rng.normal(0, 0.04), ln, c.r * rng.uniform(0.98, 1.02), mother=c.id, born=t)
                log[d.id] = {"id": d.id, "mother": c.id, "born_min": round(t, 1), "divided_min": ""}
                new_id[0] += 1
                born.append(d)
            log[c.id]["divided_min"] = round(t, 1)
            c.dead = True
    cells[:] = [c for c in cells if not getattr(c, "dead", False)] + born


def beads(cells):
    """Each rod as a row of discs along its axis: owner, offset along the axis, x, y."""
    own, s, = [], []
    for i, c in enumerate(cells):
        n = max(2, int(math.ceil(2 * c.axis / (0.6 * c.r))) + 1)
        own.extend([i] * n)
        s.extend(np.linspace(-c.axis, c.axis, n))
    own, s = np.array(own), np.array(s)
    return own, s


def relax(cells, iters=150):
    """Pushes apart the rods that overlap. Each rod moves as a solid: the
    pushes on its discs make it slide and turn."""
    n = len(cells)
    if n < 2:
        return
    own, s = beads(cells)
    cx = np.array([c.x for c in cells])
    cy = np.array([c.y for c in cells])
    th = np.array([c.th for c in cells])
    r = np.array([c.r for c in cells])[own]

    def pos():
        return cx[own] + s * np.cos(th[own]), cy[own] + s * np.sin(th[own])

    X, Y = pos()
    close = np.hypot(X[:, None] - X[None], Y[:, None] - Y[None]) < r[:, None] + r[None] + 8
    I, J = np.nonzero(np.triu(close, 1) & (own[:, None] != own[None]))
    if len(I) == 0:
        return
    for _ in range(iters):
        X, Y = pos()
        dx, dy = X[J] - X[I], Y[J] - Y[I]
        dist = np.maximum(np.hypot(dx, dy), 1e-3)
        over = r[I] + r[J] - 0.5 - dist
        if over.max() < 0.2:
            break
        f = 0.5 * np.maximum(over, 0) / dist
        FX, FY = np.zeros(len(own)), np.zeros(len(own))
        np.add.at(FX, I, -f * dx)
        np.add.at(FY, I, -f * dy)
        np.add.at(FX, J, f * dx)
        np.add.at(FY, J, f * dy)
        hit = (FX != 0) | (FY != 0)
        # the motion of a solid closest to the pushes: a slide and a turn
        cnt = np.bincount(own, hit, n)
        mx = np.bincount(own, FX, n) / np.maximum(cnt, 1)
        my = np.bincount(own, FY, n) / np.maximum(cnt, 1)
        perp = -FX * np.sin(th[own]) + FY * np.cos(th[own])
        torque = np.bincount(own, s * perp, n)
        inertia = np.bincount(own, hit * s * s, n) + np.bincount(own, hit * r * r, n)
        cx += 0.8 * mx
        cy += 0.8 * my
        th += 0.8 * torque / np.maximum(inertia, 1e-6)
    for i, c in enumerate(cells):
        c.x, c.y, c.th = float(cx[i]), float(cy[i]), float(th[i])


def render(rng, cells, base, static):
    """Each pixel takes its look from the nearest cell: u, its distance to
    that cell's axis over the cell's half width (< 1 inside)."""
    ids = np.zeros((S, S), np.uint16)
    umin = np.full((S, S), 9.0, np.float32)
    shade = np.zeros((S, S), np.float32)
    for c in cells:
        ext = c.length / 2 + 2 * c.r
        y0, y1 = max(int(c.y - ext), 0), min(int(c.y + ext) + 1, S)
        x0, x1 = max(int(c.x - ext), 0), min(int(c.x + ext) + 1, S)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ux, uy = math.cos(c.th), math.sin(c.th)
        along = (xx - c.x) * ux + (yy - c.y) * uy
        t = np.clip(along, -c.axis, c.axis)
        d = np.hypot(xx - c.x - t * ux, yy - c.y - t * uy)
        # the septum pinches the middle as division comes
        u = d / (c.r * (1 - 0.7 * c.pinch * np.exp(-(along / (0.6 * c.r)) ** 2)))
        w = u < umin[y0:y1, x0:x1]
        umin[y0:y1, x0:x1][w] = u[w]
        shade[y0:y1, x0:x1][w] = c.shade
        ids[y0:y1, x0:x1][w & (u < 1)] = c.id
    inside = umin < 1
    # phase contrast: a dark cell with a bright halo around it
    delta = static + np.where(inside, -62 + shade + 14 * umin ** 2 + 8 * (smooth_noise(rng, (S, S), 2) - 0.5), 0) \
        + 26 * np.exp(-((umin - 1.3) / 0.22) ** 2)
    # where two cells touch: a thin bright line between them in the image,
    # background between them in the mask
    edge = np.zeros((S, S), bool)
    e = (ids[1:] != ids[:-1]) & (ids[1:] > 0) & (ids[:-1] > 0)
    edge[1:] |= e
    edge[:-1] |= e
    e = (ids[:, 1:] != ids[:, :-1]) & (ids[:, 1:] > 0) & (ids[:, :-1] > 0)
    edge[:, 1:] |= e
    edge[:, :-1] |= e
    delta += 30 * edge
    img = (base + delta).clip(0, 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.9)), np.float32)
    img += rng.normal(0, 4, img.shape)
    mask = ((ids > 0) & ~edge).astype(np.uint8) * 255
    return img.clip(0, 255).astype(np.uint8), mask, ids


def background(rng):
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.2 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.04) * (xx - 0.5)
    base = (rng.uniform(125, 150) * light * (0.96 + 0.08 * smooth_noise(rng, (S, S), 64))).astype(np.float32)
    static = np.zeros((S, S), np.float32)
    yy, xx = np.mgrid[0:S, 0:S]
    for _ in range(rng.integers(4, 10)):
        x, y = rng.uniform(0, S, 2)
        rr = rng.uniform(1.5, 4)
        q = np.hypot((xx - x) / rr, (yy - y) / (rr * rng.uniform(0.5, 1)))
        static -= np.where(q < 1, rng.uniform(25, 50), 0)
    return base, static


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    until = sys.argv[3] if len(sys.argv) > 3 else "confluence"
    every = float(sys.argv[4]) if len(sys.argv) > 4 else 3
    confluence = until == "confluence"
    minutes = 12 * 60 if confluence else float(until)
    rng = np.random.default_rng(seed)
    rng_img = np.random.default_rng(seed + 1)      # the look: does not change the cells' lives
    base, static = background(rng_img)

    # 3 cells far apart, at different points of their cycle
    cells, log = [], {}
    r = WIDTH / UM / 2
    for i, (fx, fy) in enumerate([(0.3, 0.33), (0.7, 0.35), (0.5, 0.7)], 1):
        c = Rod(rng, i, fx * S + rng.normal(0, 12), fy * S + rng.normal(0, 12), rng.uniform(0, math.pi),
                2.0 / UM, r)
        c.birth_length = c.length
        c.length *= 1 + rng.uniform(0, 0.8)     # somewhere in its cycle
        cells.append(c)
        log[i] = {"id": i, "mother": "", "born_min": "", "divided_min": ""}
    new_id = [4]

    frames, dt, t, k = [], 0.5, 0.0, 0
    n_frames = int(round(minutes / every)) + 1
    while k < n_frames:
        if t >= k * every - 1e-6:
            img, mask, ids = render(rng_img, cells, base, static)
            frames.append((t, img, mask, ids))
            cover = (ids > 0).mean()
            print(f"t = {t:5.1f} min: {len(cells)} cells, {100 * cover:.0f} % of the field")
            k += 1
            if confluence and cover >= CONFLUENT:
                break
        step(rng, cells, dt, t + dt, new_id, log)
        relax(cells)
        t += dt

    for sub in ("imgs", "masks", "ids"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    w = max(2, len(str(len(frames) - 1)))
    for k, (t, img, mask, ids) in enumerate(frames):
        Image.fromarray(img, "L").save(out / "imgs" / f"frame_{k:0{w}d}.png")
        Image.fromarray(mask, "L").save(out / "masks" / f"frame_{k:0{w}d}_mask.png")
        Image.fromarray(ids.astype(np.uint16)).save(out / "ids" / f"frame_{k:0{w}d}_ids.png")
    with open(out / "lineage.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "mother", "born_min", "divided_min"])
        wr.writeheader()
        for i in sorted(log):
            wr.writerow(log[i])
    gif = []
    for t, img, _, _ in frames:
        im = Image.fromarray(img).convert("P")
        ImageDraw.Draw(im).text((10, 10), f"t = {t:.0f} min", fill=255)
        gif.append(im)
    gif[0].save(out / "timelapse.gif", save_all=True, append_images=gif[1:], duration=250, loop=0)
    print(f"{len(frames)} frames in {out}")


if __name__ == "__main__":
    main()
