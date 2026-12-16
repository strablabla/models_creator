"""Builds data_examples/training/yeast/levures_timelapse/: a synthetic brightfield timelapse
of budding yeast (haploid Saccharomyces cerevisiae) growing on glucose, one
image every 6 minutes for 2 hours (21 images, t = 0 to 120 min), starting
from 3 cells.

The cells follow a simple model of the budding yeast cell cycle in rich
medium with glucose (YPD, 30 °C), where the population doubles in about
90 minutes:

- The volume of each cell, bud included, grows exponentially, doubling in
  90 min (k = ln 2 / 90 per minute).
- G1 (no bud) ends at START, once the cell reaches about 40 µm³ (size
  control), and after at least 10 min. A mother, already big enough, buds
  again about 12 min after a division; a newborn daughter, smaller, stays
  about 30 min in G1 to grow first. A cell's cycle is thus about 85 min for
  a mother and about 105 min for a daughter.
- At START a bud appears on the edge. During the budded phase (S, G2, M:
  about 75 min) almost all the growth goes into the bud; the mother hardly
  grows. At cytokinesis the bud, then about 2/3 of the mother's volume,
  becomes a daughter cell, which stays where it is, against its mother.
- Haploid cells bud axially: a mother's new bud appears next to its
  previous one, a daughter's first bud next to the site where it was born.
  This gives the compact microcolonies seen under the microscope.
- The cells lie on an agar pad: they move only when pushed by their
  neighbours as they grow.

Every duration has about 10 % of random variation, and the 3 starting
cells are at different points of their cycle (not in sync), so 2 hours give
about 3 x 2^(120/90) ≈ 7 to 9 cells, buds not counted.

    uv run data_examples/make_levures_timelapse.py [folder] [seed] [minutes] [every]

With "confluence" in place of minutes, it runs until the cells cover 85 %
of the field (confluence), the last image being the first to reach it.

imgs/frame_NN.png: 512 x 512, 8-bit gray, frame NN at t = NN x every
minutes (6 by default).
masks/frame_NN_mask.png: 0 / 255, the cells and their buds.
ids/frame_NN_ids.png: 16-bit, the number of each cell (a bud has the
number of the daughter it becomes), for tracking ground truth.
lineage.csv: each cell, its mother, the time its bud appeared and the time
it became a cell of its own (empty for the 3 starting cells).
timelapse.gif: the sequence, with the time, to look at it.

data_examples/training/yeast/levures_confluence is made with
    data_examples/training/yeast/levures_confluence 2026 confluence
the same 3 cells as levures_timelapse, until confluence.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 512
UM = 0.12                       # µm per pixel
K = math.log(2) / 90            # growth rate per minute (doubling in 90 min)
V_START = 40.0                  # µm³, size at START (end of G1)
G1_MIN = 10.0                   # min, shortest G1
G1_MOTHER = 12.0                # min, G1 of a mother after a division
BUDDED = 75.0                   # min, S + G2 + M
MOTHER_SHARE = 0.1              # part of the growth kept by a budded mother
CONFLUENT = 0.85                # part of the field covered by cells: confluence
OUT = Path(__file__).resolve().parent / "training" / "yeast" / "levures_timelapse"


def radius_px(v):
    """Radius in px of a sphere of v µm³."""
    return (3 * v / (4 * math.pi)) ** (1 / 3) / UM


def smooth_noise(rng, shape, scale):
    small = rng.random((max(shape[0] // scale, 2), max(shape[1] // scale, 2)))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, np.float32) / 255


class Cell:
    def __init__(self, rng, ident, x, y, v, mother=None, born=None, scar=None):
        self.id, self.x, self.y, self.v = ident, x, y, v
        self.mother, self.born, self.bud_at = mother, born, None
        self.scar = scar if scar is not None else rng.uniform(0, 2 * math.pi)   # where the next bud goes
        self.g1 = 0.0                       # minutes spent in G1
        self.g1_min = G1_MIN * rng.uniform(0.9, 1.1) if mother is not None else G1_MOTHER
        self.bud = None                     # (id, volume, angle, minutes budded, length of the budded phase)
        # its look, kept from frame to frame
        self.vac = (rng.normal(0, 0.15), rng.normal(0, 0.15), rng.uniform(0.3, 0.5), rng.uniform(-14, -6)) \
            if rng.random() < 0.75 else None
        self.light = rng.uniform(4, 14)
        self.aspect = rng.uniform(1.0, 1.12)

    @property
    def r(self):
        return radius_px(self.v)

    def bud_pos(self):
        bid, vb, ang, _, _ = self.bud
        rb = radius_px(vb)
        d = self.r + 0.8 * rb            # a little inside the mother: the neck
        return self.x + d * math.cos(ang), self.y + d * math.sin(ang), rb


def step(rng, cells, dt, t, new_id, log):
    """Grows the cells by dt minutes. New daughters are appended to cells."""
    born = []
    for c in cells:
        if c.bud is None:
            c.v *= math.exp(K * dt)
            c.g1 += dt
            if c.v >= V_START * rng.uniform(0.97, 1.03) and c.g1 >= c.g1_min:
                # START: a bud next to the last division site (axial budding)
                ang = c.scar + rng.choice([-1, 1]) * rng.uniform(0.6, 1.0)
                c.bud = [new_id[0], 0.3, ang, 0.0, BUDDED * rng.uniform(0.9, 1.1)]
                log[new_id[0]] = {"id": new_id[0], "mother": c.id, "bud_appears_min": round(t, 1), "cell_min": ""}
                new_id[0] += 1
        else:
            grown = (c.v + c.bud[1]) * (math.exp(K * dt) - 1)
            c.v += MOTHER_SHARE * grown
            c.bud[1] += (1 - MOTHER_SHARE) * grown
            c.bud[3] += dt
            if c.bud[3] >= c.bud[4]:
                # cytokinesis: the bud becomes a cell; next to it the mother buds again
                bx, by, _ = c.bud_pos()
                ang = c.bud[2]
                d = Cell(rng, c.bud[0], bx, by, c.bud[1], mother=c.id, born=t, scar=ang + math.pi)
                log[d.id]["cell_min"] = round(t, 1)
                born.append(d)
                c.scar, c.bud, c.g1 = ang, None, 0.0
                c.g1_min = G1_MOTHER * rng.uniform(0.9, 1.1)
    cells.extend(born)


def relax(cells, iters=60):
    """Pushes apart the cells and buds that overlap (they may touch, and
    squeeze a little). A bud turns around its mother when pushed."""
    n = len(cells)
    cx = np.array([c.x for c in cells], float)
    cy = np.array([c.y for c in cells], float)
    rc = np.array([c.r for c in cells], float)
    B = np.array([i for i, c in enumerate(cells) if c.bud is not None], int)
    rb = np.array([radius_px(cells[i].bud[1]) for i in B], float)
    ang = np.array([cells[i].bud[2] for i in B], float)
    R = np.concatenate([rc, rb])
    own = np.concatenate([np.arange(n), B])

    def buds():
        d = rc[B] + 0.8 * rb
        return cx[B] + d * np.cos(ang), cy[B] + d * np.sin(ang)

    bx, by = buds()
    X, Y = np.concatenate([cx, bx]), np.concatenate([cy, by])
    # the pairs that can meet during this relaxation (not a mother and its bud)
    close = np.hypot(X[:, None] - X[None], Y[:, None] - Y[None]) < R[:, None] + R[None] + 6
    I, J = np.nonzero(np.triu(close, 1) & (own[:, None] != own[None]))
    if len(I) == 0:
        return
    for _ in range(iters):
        bx, by = buds()
        X, Y = np.concatenate([cx, bx]), np.concatenate([cy, by])
        dx, dy = X[J] - X[I], Y[J] - Y[I]
        dist = np.maximum(np.hypot(dx, dy), 1e-3)
        over = R[I] + R[J] - 1.5 - dist
        if over.max() < 0.3:
            break
        s = 0.4 * np.maximum(over, 0) / dist
        DX, DY = np.zeros(len(R)), np.zeros(len(R))
        np.add.at(DX, I, -s * dx)
        np.add.at(DY, I, -s * dy)
        np.add.at(DX, J, s * dx)
        np.add.at(DY, J, s * dy)
        cx += DX[:n]
        cy += DY[:n]
        if len(B):
            # a bud turns around its mother, and drags it a little
            nbx, nby = bx + DX[n:], by + DY[n:]
            np.add.at(cx, B, 0.3 * DX[n:])
            np.add.at(cy, B, 0.3 * DY[n:])
            ang = np.arctan2(nby - cy[B], nbx - cx[B])
    for i, c in enumerate(cells):
        c.x, c.y = float(cx[i]), float(cy[i])
    for k, i in enumerate(B):
        cells[i].bud[2] = float(ang[k])


def draw_body(rng, delta, mask, ids, x, y, r, aspect, t, light, vac, ident):
    if r < 2:
        return
    a, b = r * aspect, r / aspect ** 0.5
    y0, y1 = max(int(y - 1.4 * a - 3), 0), min(int(y + 1.4 * a + 4), S)
    x0, x1 = max(int(x - 1.4 * a - 3), 0), min(int(x + 1.4 * a + 4), S)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - x, yy - y
    q = np.sqrt(((dx * math.cos(t) + dy * math.sin(t)) / a) ** 2 + ((-dx * math.sin(t) + dy * math.cos(t)) / b) ** 2)
    inside = q < 1
    d = np.where(inside, light, 0).astype(np.float32)
    d -= 55 * np.exp(-((q - 0.93) / 0.07) ** 2)                 # dark rim (the wall)
    d += 22 * np.exp(-((q - 1.12) / 0.08) ** 2)                 # bright halo outside
    if vac is not None and r > 8:
        ox, oy, fr, dv = vac
        qv = np.hypot(dx - ox * r, dy - oy * r) / (fr * r)
        d += np.where(qv < 1, dv, 0) - 10 * np.exp(-((qv - 1) / 0.12) ** 2)
    d += np.where(inside, 8 * (smooth_noise(rng, q.shape, 3) - 0.5), 0)
    delta[y0:y1, x0:x1] += d
    mask[y0:y1, x0:x1][inside] = 255
    ids[y0:y1, x0:x1][inside] = ident


def render(rng, cells, base, static):
    delta = static.copy()
    mask = np.zeros((S, S), np.uint8)
    ids = np.zeros((S, S), np.uint16)
    for c in cells:
        draw_body(rng, delta, mask, ids, c.x, c.y, c.r, c.aspect, c.scar, c.light, c.vac, c.id)
        if c.bud is not None:
            bx, by, rb = c.bud_pos()
            draw_body(rng, delta, mask, ids, bx, by, rb, 1.05, c.bud[2], c.light, None, c.bud[0])
    img = (base + delta).clip(0, 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), mask, ids


def background(rng):
    """The lighting and the debris, the same in every frame."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.25 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.04) * (xx - 0.5)
    base = (rng.uniform(135, 165) * light * (0.96 + 0.08 * smooth_noise(rng, (S, S), 64))).astype(np.float32)
    static = np.zeros((S, S), np.float32)
    for _ in range(rng.integers(6, 15)):
        x, y = rng.uniform(0, S, 2)
        r = rng.uniform(2, 5)
        yy2, xx2 = np.mgrid[0:S, 0:S]
        q = np.hypot((xx2 - x) / r, (yy2 - y) / (r * rng.uniform(0.4, 1)))
        static -= np.where(q < 1, rng.uniform(25, 55), 0)
    return base, static


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    until = sys.argv[3] if len(sys.argv) > 3 else "120"
    every = float(sys.argv[4]) if len(sys.argv) > 4 else 6
    confluence = until == "confluence"
    minutes = 24 * 60 if confluence else float(until)
    rng = np.random.default_rng(seed)
    # the look of the images draws from its own generator: the cells' lives
    # depend on the seed only, not on how they are drawn
    rng_img = np.random.default_rng(seed + 1)
    base, static = background(rng_img)

    # 3 cells, far enough apart to grow, at different points of their cycle
    cells, log, new_id = [], {}, [4]
    centres = [(0.33, 0.37), (0.66, 0.33), (0.49, 0.67)]
    for i, (x, y) in enumerate(centres, 1):
        c = Cell(rng, i, x * S + rng.normal(0, 15), y * S + rng.normal(0, 15), 0)
        log[i] = {"id": i, "mother": "", "bud_appears_min": "", "cell_min": ""}
        cells.append(c)
    # a daughter early in G1, a mother about to bud, a mother with a bud half grown
    cells[0].v, cells[0].g1, cells[0].g1_min = 31.0, 0.0, G1_MIN
    cells[1].v, cells[1].g1 = 39.0, 8.0
    cells[2].v = 46.0
    cells[2].bud = [new_id[0], 14.0, rng.uniform(0, 2 * math.pi), 38.0, BUDDED]
    log[new_id[0]] = {"id": new_id[0], "mother": 3, "bud_appears_min": "", "cell_min": ""}   # before t = 0
    new_id[0] += 1
    relax(cells)

    frames, dt, t, k = [], 1.0, 0.0, 0
    n_frames = int(round(minutes / every)) + 1
    while k < n_frames:
        if t >= k * every - 1e-6:
            img, mask, ids = render(rng_img, cells, base, static)
            frames.append((t, img, mask, ids))
            n_buds = sum(c.bud is not None and radius_px(c.bud[1]) >= 2 for c in cells)
            cover = (mask > 0).mean()
            print(f"t = {t:5.0f} min: {len(cells)} cells, {n_buds} buds, {100 * cover:.0f} % of the field")
            k += 1
            if confluence and cover >= CONFLUENT:
                break
        step(rng, cells, dt, t + dt, new_id, log)
        relax(cells)
        t += dt

    for sub in ("imgs", "masks", "ids"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    w = max(2, len(str(len(frames) - 1)))   # digits of the frame numbers
    for k, (t, img, mask, ids) in enumerate(frames):
        Image.fromarray(img, "L").save(out / "imgs" / f"frame_{k:0{w}d}.png")
        Image.fromarray(mask, "L").save(out / "masks" / f"frame_{k:0{w}d}_mask.png")
        Image.fromarray(ids.astype(np.uint16)).save(out / "ids" / f"frame_{k:0{w}d}_ids.png")
    with open(out / "lineage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "mother", "bud_appears_min", "cell_min"])
        w.writeheader()
        for i in sorted(log):
            w.writerow(log[i])
    gif = []
    for t, img, _, _ in frames:
        im = Image.fromarray(img).convert("P")
        dr = ImageDraw.Draw(im)
        dr.text((10, 10), f"t = {t:.0f} min", fill=0)
        gif.append(im)
    gif[0].save(out / "timelapse.gif", save_all=True, append_images=gif[1:], duration=300, loop=0)
    print(f"{len(frames)} frames in {out}")


if __name__ == "__main__":
    main()
