"""Builds data_examples/tests/yeast/yeast_timelapse_50imgs/: a synthetic brightfield
timelapse of budding yeast growing on an agar pad, drawn as the overlap sets
of make_levures_6classes.py (same look, same 6 classes of overlapping masks),
so that the models trained on them can be tried on a sequence.

The cells live as in make_levures_timelapse.py (haploid S. cerevisiae in
glucose, the population doubling in about 90 min): the volume grows
exponentially; at START (about 40 µm³, after a short G1) a bud appears next
to the last division site (axial budding); the bud takes almost all the
growth for about 75 min, then becomes a daughter cell against its mother;
the cells move only when their neighbors push them. Here a pixel is 0.14 µm,
so that the cells (radius about 13 to 17 px) are the size of those of the
overlap sets (11 to 18 px).

At t = 0 some 20 cells lie scattered over the field, each at its own point of
the cycle (some with a bud); one image every 5 minutes, 50 images (4 h 05),
they grow into microcolonies of a few dozen cells.

Each image, every cell takes one of the 3 cell classes (Cell A, B, C) that no
cell within GAP px has, and every bud one of the 3 bud classes the same way,
keeping its class of the image before when it can (a newborn daughter takes
a cell class). In a dense colony 3 classes do not always suffice: the
coloring is tried a few times, and the cells left touching a neighbor of the
same class are counted as conflicts.

    uv run data_examples/make_yeast_timelapse.py [frames] [folder] [seed] [every] [cells]

frames: 50; every: minutes between images (5); cells: at t = 0 (20).

imgs/frame_NN.png: 512 x 512, 8-bit gray.
masks/frame_NN_mask.png: the class bits, as make_levures_6classes.py with
`overlap` (class k: bit k - 1, a bud over its mother: 9), with classes.json.
ids/frame_NN_ids.png: 16-bit, the number of each cell, the same in every
image (a bud has the number of the daughter it becomes; where a bud lies
over its mother, the bud), for tracking ground truth.
tracks.csv: each cell and bud in each image: its kind, class, mother,
centre and area.
lineage.csv: each cell, its mother, the time its bud appeared and the time
it became a cell of its own.
timelapse.gif: the sequence, with the time, to look at it.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import make_levures_timelapse as mlt
from make_celegans_timelapse import neighbors
from make_levures import S, bubble, debris, ellipse_q, smooth_noise
from make_levures_6classes import BUDS, CELLS, COLORS, GAP, NAMES, shape

OUT = Path(__file__).resolve().parent / "tests" / "yeast" / "yeast_timelapse_50imgs"
mlt.UM = 0.14            # µm per px: the cells the size of the overlap sets'
MIN_BUD = 3.0            # px, radius from which a bud is seen (and in the mask)
TRIES = 30               # colorings tried when 3 classes do not suffice


class Obj:
    """A cell or a bud as drawn in one image."""
    def __init__(self, ident, kind, mother, x, y, a, b, t):
        self.id, self.kind, self.mother = ident, kind, mother
        self.x, self.y, self.a, self.b, self.t = x, y, a, b, t


def start(rng, n):
    """n cells scattered over the field, each at its own point of the cycle."""
    cells, log, new_id = [], {}, [n + 1]
    for i in range(1, n + 1):
        x, y = rng.uniform(25, S - 25, 2)
        c = mlt.Cell(rng, i, x, y, 0)
        log[i] = {"id": i, "mother": "", "bud_appears_min": "", "cell_min": ""}
        if rng.random() < 0.45:
            # in G1: a daughter still small, or a mother about to bud
            c.v, c.g1 = rng.uniform(25, 39), rng.uniform(0, 25)
        else:
            # budded, the bud grown for some time already
            c.v = rng.uniform(40, 47)
            done = rng.uniform(0, mlt.BUDDED)
            vb = 0.3 + (1 - mlt.MOTHER_SHARE) * c.v * (math.exp(mlt.K * done) - 1)
            c.bud = [new_id[0], vb, rng.uniform(0, 2 * math.pi), done, mlt.BUDDED * rng.uniform(0.9, 1.1)]
            log[new_id[0]] = {"id": new_id[0], "mother": i, "bud_appears_min": "", "cell_min": ""}
            new_id[0] += 1
        cells.append(c)
    mlt.relax(cells, iters=200)
    return cells, log, new_id


def look(rng, looks, ident, kind):
    """The look of a cell or a bud, kept from image to image (a bud that
    becomes a cell gets a cell's look, its light kept)."""
    old = looks.get(ident)
    if old is None or old["kind"] != kind:
        lk = {"kind": kind, "light": old["light"] if old else rng.uniform(4, 14)}
        if kind == "cell":
            lk["aspect"], lk["t"] = rng.uniform(1.0, 1.15), rng.uniform(0, math.pi)
            lk["vac"] = (rng.normal(0, 0.2), rng.normal(0, 0.2), rng.uniform(0.3, 0.5), rng.uniform(0.85, 1),
                         rng.uniform(-14, -6)) if rng.random() < 0.7 else None
        else:
            lk["aspect"], lk["vac"] = rng.uniform(1.0, 1.15), None
        looks[ident] = lk
    return looks[ident]


def objects(rng, cells, looks):
    """The cells and the buds big enough to be seen, mothers before their buds."""
    out = []
    for c in cells:
        lk = look(rng, looks, c.id, "cell")
        r, s = c.r, math.sqrt(lk["aspect"])
        out.append(Obj(c.id, "cell", c.mother, c.x, c.y, r * s, r / s, lk["t"]))
        if c.bud is not None:
            bx, by, rb = c.bud_pos()
            if rb >= MIN_BUD:
                lk = look(rng, looks, c.bud[0], "bud")
                out.append(Obj(c.bud[0], "bud", c.id, bx, by, rb * lk["aspect"], rb, c.bud[2]))
    return out


def paint(rng, delta, box, q, o, lk):
    """The look of one object, in front of what is already there (as
    make_levures_6classes.paint, the look kept from image to image)."""
    y0, y1, x0, x1 = box
    inside = q < 1
    delta[y0:y1, x0:x1][inside] *= 0.35       # what lies under it shows faintly through
    d = np.where(inside, lk["light"], 0).astype(np.float32)
    d -= 55 * np.exp(-((q - 0.93) / 0.07) ** 2)                            # dark rim (the wall)
    d += 22 * np.exp(-((q - 1.12) / 0.08) ** 2) * (q >= 1)                 # bright halo outside
    if lk["vac"] is not None:
        ox, oy, fr, asp, dv = lk["vac"]
        vr = fr * min(o.a, o.b)
        qv = ellipse_q(o.x + ox * o.a, o.y + oy * o.b, vr, vr * asp, o.t, box)
        d += np.where(qv < 1, dv, 0) - 10 * np.exp(-((qv - 1) / 0.12) ** 2)
    d += np.where(inside, 10 * (smooth_noise(rng, q.shape, 3) - 0.5), 0)   # granular cytoplasm
    delta[y0:y1, x0:x1] += d


def color(rng, objs, near, choices, cls):
    """Classes for objs (all of one kind), from `choices`: each keeps its class
    of the image before when no neighbor has it. DSATUR (the object whose
    colored neighbors have the most classes first); tried again in other
    orders while some neighbors share a class. Returns the conflicts."""
    best = None
    for k in range(TRIES):
        new, conflicts, left = {}, 0, {o.id for o in objs}
        tie = {i: rng.random() for i in left} if k else {i: -i for i in left}
        while left:
            i = max(left, key=lambda j: (len({new[n] for n in near[j] if n in new}), len(near[j]), tie[j]))
            left.discard(i)
            taken = {new[n] for n in near[i] if n in new}
            free = [c for c in choices if c not in taken]
            if cls.get(i) in free:
                new[i] = cls[i]
            elif free:
                new[i] = free[rng.integers(len(free))]
            else:
                new[i] = cls[i] if cls.get(i) in choices else choices[0]
                conflicts += 1
        if best is None or conflicts < best[1]:
            best = new, conflicts
        if conflicts == 0:
            break
    cls.update(best[0])
    return best[1]


def frame(rng, objs, looks, cls, base, static):
    delta = static.copy()
    bits = np.zeros((S, S), np.uint8)
    ids = np.zeros((S, S), np.uint16)
    drawn = []
    for o in objs:
        s = shape(o.x, o.y, o.a, o.b, o.t)
        if s is None:
            continue
        box, q = s
        paint(rng, delta, box, q, o, looks[o.id])
        drawn.append((o, q < 1, box))
    conflicts = 0
    for kind, choices in (("cell", CELLS), ("bud", BUDS)):
        part = [d for d in drawn if d[0].kind == kind]
        conflicts += color(rng, [d[0] for d in part], neighbors(part, GAP), list(choices), cls)
    seen = []
    for o, inside, (y0, y1, x0, x1) in drawn:
        bits[y0:y1, x0:x1][inside] |= np.uint8(1 << (cls[o.id] - 1))
        ids[y0:y1, x0:x1][inside] = o.id
        ys, xs = np.nonzero(inside)
        seen.append((o, int(inside.sum()), (xs.mean() + x0, ys.mean() + y0)))
    img = (base + delta).clip(0, 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), bits, ids, seen, conflicts


def background(rng):
    """Lighting as make_levures_6classes.make; debris and bubbles stay put."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.25 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.04) * (xx - 0.5)
    base = (rng.uniform(130, 170) * light * (0.96 + 0.08 * smooth_noise(rng, (S, S), 64))).astype(np.float32)
    static = np.zeros((S, S), np.float32)
    for _ in range(rng.integers(5, 25)):
        debris(rng, static)
    for _ in range(rng.integers(0, 3)):
        bubble(rng, static)
    return base, static


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5050
    every = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    n0 = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    rng = np.random.default_rng(seed)
    # the look of the images draws from its own generator: the cells' lives
    # depend on the seed only, not on how they are drawn
    rng_img = np.random.default_rng(seed + 1)
    base, static = background(rng_img)
    cells, log, new_id = start(rng, n0)
    for d in ("imgs", "masks", "ids"):
        (out / d).mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(frames - 1)))
    looks, cls, rows, gif, conflicts = {}, {}, [], [], 0
    t, dt = 0.0, 1.0
    for k in range(frames):
        while t < k * every - 1e-6:
            mlt.step(rng, cells, dt, t + dt, new_id, log)
            mlt.relax(cells)
            t += dt
        img, bits, ids, seen, c = frame(rng_img, objects(rng_img, cells, looks), looks, cls, base, static)
        conflicts += c
        name = f"frame_{k:0{width}d}"
        Image.fromarray(img, "L").save(out / "imgs" / f"{name}.png")
        Image.fromarray(bits, "L").save(out / "masks" / f"{name}_mask.png")
        Image.fromarray(ids).save(out / "ids" / f"{name}_ids.png")
        for o, area, (cx, cy) in seen:
            rows.append([k, round(t), o.id, o.kind, NAMES[cls[o.id] - 1], o.mother or "",
                         round(cx, 1), round(cy, 1), area])
        g = Image.fromarray(img, "L").convert("RGB")
        ImageDraw.Draw(g).text((8, 6), f"t = {t:.0f} min", fill=(255, 255, 255))
        gif.append(g.convert("P", palette=Image.ADAPTIVE))
        n_cells = sum(o.kind == "cell" for o, _, _ in seen)
        print(f"t = {t:4.0f} min: {n_cells} cells, {len(seen) - n_cells} buds, "
              f"{100 * (bits > 0).mean():.0f} % of the field, {c} conflicts")
    with open(out / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_min", "id", "kind", "class", "mother", "centre_x", "centre_y", "area_px"])
        wr.writerows(rows)
    with open(out / "lineage.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "mother", "bud_appears_min", "cell_min"])
        wr.writeheader()
        for i in sorted(log):
            wr.writerow(log[i])
    gif[0].save(out / "timelapse.gif", save_all=True, append_images=gif[1:], duration=200, loop=0)
    classes = [{"name": n, "color": c} for n, c in zip(NAMES, COLORS)]
    (out / "classes.json").write_text(json.dumps({"overlap": True, "classes": classes}, indent=1), encoding="utf-8")
    print(f"{frames} images in {out}, every {every:g} min; {conflicts} class conflicts over all images")


if __name__ == "__main__":
    main()
