"""Builds data_examples/tests/celegans/celegans_timelapse_zoom6_50imgs/: a synthetic
brightfield timelapse of C. elegans worms crawling on an agar plate, drawn as
in make_celegans_overlap.py (same worms, same zoom out, same masks of
overlapping classes), one image per second.

The worms move as C. elegans crawls on agar:

- Undulation: the head sweeps from side to side as the worm moves forward,
  with a wavelength of about 0.65 body length, and the body follows the path
  of the head (each point of the body goes where the point ahead of it was),
  so the whole worm traces a sinusoidal track, as in the groove it leaves in
  the agar.
- Speed: adults about 0.2 mm/s (an adult is about 1 mm long), larvae about
  0.1 mm/s, each worm its own (±20 %).
- Direction: the mean heading drifts slowly at random; near the edge of the
  plate area simulated (a little wider than the field) a worm turns back.
- Reversals: about 1.5 a minute, each 2 to 5 s long: the worm backs up, the
  tail leading, then goes forward again in a new direction.

Worms crawl over each other freely; the field is a little smaller than the
area simulated, so worms come in and leave. Eggs and specks of dust stay
where they are.

Each image, every worm takes one of the 3 worm classes that no worm within
GAP px has, keeping its class of the image before when it can (a worm's
class may change when a new neighbor has it). If all 3 are taken (about 2 %
of the worms of an image at the default density), it keeps its class anyway,
touching a neighbor of the same class, and is counted as a conflict.

    uv run data_examples/make_celegans_timelapse.py [frames] [folder] [seed] [zoom out] [every]

frames: 50 by default; zoom out: 6 by default (adults about 53 px long, 5 px
wide, as celegans_overlap_zoom6_*); every: seconds between images (1).

imgs/frame_NN.png: 512 x 512, 8-bit gray.
masks/frame_NN_mask.png: the class bits, as in make_celegans_overlap.py
(Worm A, B, C: bits 0-2, Egg: bit 3), with classes.json.
ids/frame_NN_ids.png: 16-bit, the number of each worm, the same in every
image, for tracking ground truth (where two worms cross, the one on top).
tracks.csv: each worm in each image: its class, its head, its centre, its
area, whether it is backing up.
timelapse.gif: the sequence, with the time, to look at it (10x faster).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_dilation, label

import make_celegans_overlap as mco
import make_vers_celegans

OUT_SIZE = 512
OUT = Path(__file__).resolve().parent / "tests" / "celegans" / "celegans_timelapse_zoom6_50imgs"
NAMES, COLORS, WORMS, EGG, GAP = mco.NAMES, mco.COLORS, mco.WORMS, mco.EGG, mco.GAP

DS = 2.0                 # px (drawing scale) between two points of a body
PX_PER_MM = 320.0        # drawing scale: an adult (260-380 px) is about 1 mm long
SPEED = {True: 0.2, False: 0.1}   # mm/s, adults / larvae
WAVE = 0.65              # wavelength of the undulation, in body lengths
SWING = 0.6              # rad, amplitude of the head's sweep
DRIFT = 0.03             # rad per step (DS), random walk of the mean heading
REVERSALS = 1.5 / 60     # per second
REV_TIME = (2.0, 5.0)    # s
MARGIN = 0.12            # the plate area simulated: the field widened by this, each side
DENSITY = 6              # worms per (512 px)^2 of field, times zoom^2 (overlap sets: 3 to 9)


class Worm:
    def __init__(self, rng, wid, S):
        self.id = wid
        self.adult = rng.random() < 0.7
        self.length = rng.uniform(260, 380) if self.adult else rng.uniform(110, 190)
        self.width = rng.uniform(13, 18) if self.adult else rng.uniform(6, 9)
        self.n = int(self.length / DS)
        s = np.linspace(0, 1, self.n)   # 0: head, 1: tail
        self.r = np.maximum(self.width * np.minimum(1, np.minimum(s / 0.12, ((1 - s) / 0.35) ** 0.8)), 1.2)
        self.v = SPEED[self.adult] * PX_PER_MM * rng.uniform(0.8, 1.2)   # px/s
        self.k_wave = 2 * math.pi / (WAVE * self.length)                # rad per px travelled
        self.reverse = 0.0              # s of backing up left
        self.carry = 0.0                # fraction of a step not yet made
        self.cls = None
        lo, hi = -MARGIN * S, (1 + MARGIN) * S
        # the body: the track of a head that crawled forward from the tail
        self.axis = rng.uniform(0, 2 * math.pi)
        self.phase = rng.uniform(0, 2 * math.pi)
        tail = rng.uniform(lo, hi, 2)
        pts = [tail]
        for _ in range(self.n - 1):
            pts.insert(0, self._next(pts[0], self.axis, rng))
        self.pts = np.array(pts)
        self.lo, self.hi, self.mid = lo, hi, S / 2

    def _next(self, end, axis, rng):
        self.phase += self.k_wave * DS
        th = axis + SWING * math.sin(self.phase)
        return end + DS * np.array([math.cos(th), math.sin(th)])

    def _out_axis(self, front):
        """Heading of the body's end `front` (0 head, -1 tail), pointing out."""
        k = max(2, int(0.15 * self.n))
        d = self.pts[0] - self.pts[k] if front == 0 else self.pts[-1] - self.pts[-1 - k]
        return math.atan2(d[1], d[0])

    def step(self, rng, dt):
        if self.reverse <= 0 and rng.random() < REVERSALS * dt:
            self.reverse = rng.uniform(*REV_TIME)
            self.axis = self._out_axis(-1)
        steps = self.v * dt / DS + self.carry
        n = int(steps)
        self.carry = steps - n
        for _ in range(n):
            back = self.reverse > 0
            end = self.pts[-1] if back else self.pts[0]
            if not (self.lo < end[0] < self.hi and self.lo < end[1] < self.hi):   # turn back inside
                to_mid = math.atan2(self.mid - end[1], self.mid - end[0])
                self.axis += 0.15 * math.atan2(math.sin(to_mid - self.axis), math.cos(to_mid - self.axis))
            self.axis += rng.normal(0, DRIFT)
            new = self._next(end, self.axis, rng)
            self.pts = np.vstack([self.pts[1:], new]) if back else np.vstack([new, self.pts[:-1]])
        was = self.reverse > 0
        self.reverse -= dt
        if was and self.reverse <= 0:   # forward again, from the head
            self.axis = self._out_axis(0)
        return was

    def body(self, S):
        """u (distance to the centerline / local half width, < 1 inside) over
        the worm's box (y0, y1, x0, x1) in the drawing, as mco.body."""
        pts, r = self.pts, self.r
        Y0, Y1 = max(int(np.floor((pts[:, 1] - r).min())) - 4, 0), min(int((pts[:, 1] + r).max()) + 5, S)
        X0, X1 = max(int(np.floor((pts[:, 0] - r).min())) - 4, 0), min(int((pts[:, 0] + r).max()) + 5, S)
        if Y1 <= Y0 or X1 <= X0:
            return None, None
        u = np.full((Y1 - Y0, X1 - X0), np.inf, np.float32)
        for (x, y), ri in zip(pts[::2], r[::2]):
            y0, y1 = max(int(y - ri - 3), 0), min(int(y + ri + 4), S)
            x0, x1 = max(int(x - ri - 3), 0), min(int(x + ri + 4), S)
            if y0 >= y1 or x0 >= x1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            w = u[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
            np.minimum(w, np.hypot(xx - x, yy - y) / ri, out=w)
        return u, (Y0, Y1, X0, X1)


def background(rng, S, k):
    """The plate: light, uneven agar, eggs and specks (they do not move)."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.35 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.05) * (xx - 0.5)
    img = (rng.uniform(170, 215) * light).astype(np.float32)
    img *= 0.95 + 0.1 * make_vers_celegans.smooth_noise(rng, (S, S), 64)
    bits = np.zeros((S, S), np.uint8)
    for _ in range(rng.integers(0, 9 * k * k)):
        mco.egg(rng, img, bits)
    for _ in range(rng.integers(3 * k * k, 15 * k * k)):
        mco.speck(rng, img)
    return img, bits


def neighbors(drawn, g):
    """Pairs of worms closer than g px (or crossing), from their masks."""
    near = {w.id: set() for w, _, _ in drawn}
    for i, (wa, ba, (a0, a1, a2, a3)) in enumerate(drawn):
        for wb, bb, (b0, b1, b2, b3) in drawn[i + 1:]:
            y0, y1, x0, x1 = max(a0 - g, b0), min(a1 + g, b1), max(a2 - g, b2), min(a3 + g, b3)
            if y0 >= y1 or x0 >= x1:
                continue
            # a's mask widened by g, against b's, where their boxes meet
            Y0, Y1, X0, X1 = y0 - g, y1 + g, x0 - g, x1 + g
            wa_ = np.zeros((Y1 - Y0, X1 - X0), bool)
            sy0, sy1, sx0, sx1 = max(a0, Y0), min(a1, Y1), max(a2, X0), min(a3, X1)
            if sy0 >= sy1 or sx0 >= sx1:
                continue
            wa_[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = ba[sy0 - a0:sy1 - a0, sx0 - a2:sx1 - a2]
            grown = binary_dilation(wa_, iterations=g)[g:-g, g:-g]
            if (grown & bb[y0 - b0:y1 - b0, x0 - b2:x1 - b2]).any():
                near[wa.id].add(wb.id)
                near[wb.id].add(wa.id)
    return near


def color(drawn, near, rng):
    """Each worm keeps its class when no neighbor has it, else takes a free
    one. The most constrained first (DSATUR: the worm whose colored neighbors
    have the most different classes, then the one with the most neighbors).
    Returns the number of conflicts."""
    worms = {w.id: w for w, _, _ in drawn}
    new, conflicts = {}, 0
    left = set(worms)
    while left:
        wid = max(left, key=lambda i: (len({new[j] for j in near[i] if j in new}), len(near[i]), -i))
        left.discard(wid)
        w = worms[wid]
        taken = {new[j] for j in near[wid] if j in new}
        free = [c for c in WORMS if c not in taken]
        if w.cls in free:
            new[wid] = w.cls
        elif free:
            new[wid] = free[rng.integers(len(free))]
        else:
            new[wid] = w.cls or WORMS[0]
            conflicts += 1
    for wid, c in new.items():
        worms[wid].cls = c
    return conflicts


def frame(worms, bg, bg_bits, S, k, rng, seed, t):
    img = bg.copy()
    drawn = []
    for w in worms:
        u, box = w.body(S)
        if u is None:
            continue
        b = u < 1
        if b.sum() < 50:
            continue
        drawn.append((w, b, box))
        mco.draw_worm(np.random.default_rng((seed, w.id, t)), img, u, box, w.adult)
    conflicts = color(drawn, neighbors(drawn, GAP * k), rng)
    # reduced to 512: the image by area; each worm where it covers half a pixel
    img = np.asarray(Image.fromarray(img).resize((OUT_SIZE, OUT_SIZE), Image.BOX), np.float32)
    plane = Image.fromarray(((bg_bits >> (EGG - 1)) & 1).astype(np.float32))
    bits = ((np.asarray(plane.resize((OUT_SIZE, OUT_SIZE), Image.BOX)) > 0.5).astype(np.uint8) << (EGG - 1))
    ids = np.zeros((OUT_SIZE, OUT_SIZE), np.uint16)
    seen = []
    for w, b, (y0, y1, x0, x1) in drawn:
        Y0, X0 = y0 // k, x0 // k
        Y1, X1 = -(-y1 // k), -(-x1 // k)
        full = np.zeros(((Y1 - Y0) * k, (X1 - X0) * k), np.float32)
        full[y0 - Y0 * k:y1 - Y0 * k, x0 - X0 * k:x1 - X0 * k] = b
        on = full.reshape(Y1 - Y0, k, X1 - X0, k).mean((1, 3)) > 0.5
        lab, n = label(on)
        on &= (np.bincount(lab.ravel(), minlength=n + 1) >= 5)[lab]   # stray tail tips
        on[lab == 0] = False
        Y1c, X1c = min(Y1, OUT_SIZE), min(X1, OUT_SIZE)
        on = on[:Y1c - Y0, :X1c - X0]
        if not on.any():
            continue
        bits[Y0:Y1c, X0:X1c][on] |= np.uint8(1 << (w.cls - 1))
        ids[Y0:Y1c, X0:X1c][on] = w.id
        ys, xs = np.nonzero(on)
        seen.append((w, int(on.sum()), (xs.mean() + X0, ys.mean() + Y0)))
    img = np.asarray(Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
                     np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), bits, ids, seen, conflicts


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 4242
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    every = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    S = OUT_SIZE * k
    mco.S = make_vers_celegans.S = S   # the helpers draw at the zoomed out scale
    rng = np.random.default_rng(seed)
    for d in ("imgs", "masks", "ids"):
        (out / d).mkdir(parents=True, exist_ok=True)
    bg, bg_bits = background(rng, S, k)
    n_worms = int(round(DENSITY * k * k * (1 + 2 * MARGIN) ** 2))
    worms = [Worm(rng, i + 1, S) for i in range(n_worms)]
    width = max(2, len(str(frames - 1)))
    rows, gif, conflicts, ids_seen = [], [], 0, set()
    for t in range(frames):
        backing = {w.id: w.step(rng, every) for w in worms} if t else {w.id: False for w in worms}
        img, bits, ids, seen, c = frame(worms, bg, bg_bits, S, k, rng, seed, t)
        conflicts += c
        name = f"frame_{t:0{width}d}"
        Image.fromarray(img, "L").save(out / "imgs" / f"{name}.png")
        Image.fromarray(bits, "L").save(out / "masks" / f"{name}_mask.png")
        Image.fromarray(ids).save(out / "ids" / f"{name}_ids.png")
        for w, area, (cx, cy) in seen:
            hx, hy = w.pts[0] / k
            rows.append([t, round(t * every, 2), w.id, NAMES[w.cls - 1], int(w.adult), round(hx, 1), round(hy, 1),
                         round(cx, 1), round(cy, 1), area, int(backing[w.id])])
            ids_seen.add(w.id)
        g = Image.fromarray(img, "L").convert("RGB")
        ImageDraw.Draw(g).text((8, 6), f"t = {t * every:.0f} s", fill=(255, 255, 255))
        gif.append(g.convert("P", palette=Image.ADAPTIVE))
        print(f"\r{t + 1}/{frames}", end="", flush=True)
    with open(out / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "worm", "class", "adult", "head_x", "head_y", "centre_x", "centre_y",
                     "area_px", "backing_up"])
        wr.writerows(rows)
    gif[0].save(out / "timelapse.gif", save_all=True, append_images=gif[1:], duration=int(100 * every), loop=0)
    classes = [{"name": n, "color": c} for n, c in zip(NAMES, COLORS)]
    (out / "classes.json").write_text(json.dumps({"overlap": True, "classes": classes}, indent=1), encoding="utf-8")
    print(f"\n{frames} images in {out}: {len(ids_seen)} worms seen ({n_worms} on the plate area simulated), "
          f"{frames * every:.0f} s, a field {k} times wider reduced to {OUT_SIZE} px; "
          f"{conflicts} class conflicts over all images")


if __name__ == "__main__":
    main()
