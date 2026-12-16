"""Builds data_examples/training/celegans/celegans_overlap_200imgs_training/: synthetic
brightfield images of C. elegans worms as in make_vers_celegans.py, but with
worms that often cross each other, and masks of overlapping classes that keep
them apart:

    1, 2, 3   Worm A, Worm B, Worm C: two worms that touch or cross never
              have the same class, so each one can be found again, with its
              whole body (the part under another worm too);
    4         Egg (eggs may lie on a worm, or touch each other);
    0         the background (specks of dust included).

The mask holds one bit per class (class k: bit k - 1; 5 = Worm A and an egg
on it, 3 = Worms A and B crossing); classes.json says so, and names the
classes. With them, Training proposes Worm A-C as interchangeable classes
(group 1-3).

Worms are translucent: where two cross, both show (the crossing is darker).
Each worm takes, at random, one of the 3 worm classes that no worm within
GAP px has (over their whole bodies); if all 3 are taken it is not put there.
About 60 % of the worms are put across one already there.

    uv run data_examples/make_celegans_overlap.py [count] [folder] [seed] [zoom out]

zoom out k (default 1): the image of a field k times wider, as from further
away: the scene is drawn at k x 512 px (as many worms, eggs and specks per
area, neighbors GAP x k apart), then reduced to 512 x 512, so every worm is k
times smaller (k = 3: adults about 107 px long, 10 px wide; k = 6: about 53 px
long, 5 px wide) and there are k^2 times as many per image. Each worm, egg and
speck is computed over its own box only, so k = 6 takes about 5 s an image.

imgs/worm_NNN.png: 512 x 512, 8-bit gray.
masks/worm_NNN_mask.png: the class bits.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, label

import make_vers_celegans
from make_vers_celegans import S, centerline, smooth_noise

OUT_SIZE = S  # the images written: 512 x 512, whatever the zoom out

OUT = Path(__file__).resolve().parent / "training" / "celegans" / "celegans_overlap_200imgs_training"
NAMES = ["Worm A", "Worm B", "Worm C", "Egg"]
COLORS = ["#ff2d55", "#00e0ff", "#ffd23f", "#3ccf91"]
WORMS, EGG = (1, 2, 3), 4
GAP = 3       # worms closer than this (px) count as neighbors
CROSS = 0.6   # share of the worms put across another one


def body(rng, worms_so_far):
    """A worm's body: u (distance to the centerline / local half width,
    < 1 inside) over its box (y0, y1, x0, x1) of the image, and whether it is
    an adult. Put across a worm already there (one of its points on one of
    the other's), or anywhere."""
    adult = rng.random() < 0.7
    length = rng.uniform(260, 380) if adult else rng.uniform(110, 190)
    width = rng.uniform(13, 18) if adult else rng.uniform(6, 9)   # half width at the middle
    pts = centerline(rng, length)
    if worms_so_far and rng.random() < CROSS:
        other = worms_so_far[rng.integers(len(worms_so_far))]
        target = other[rng.integers(int(0.15 * len(other)), int(0.85 * len(other)))]
        pts = pts - pts[rng.integers(int(0.2 * len(pts)), int(0.8 * len(pts)))] + target
    n = len(pts)
    s = np.linspace(0, 1, n)
    # tapered: round head, pointed tail
    r = np.maximum(width * np.minimum(1, np.minimum(s / 0.12, ((1 - s) / 0.35) ** 0.8)), 1.2)
    # only the worm's box is computed (the field is 512 k px wide when zoomed out)
    Y0, Y1 = max(int(np.floor((pts[:, 1] - r).min())) - 4, 0), min(int((pts[:, 1] + r).max()) + 5, S)
    X0, X1 = max(int(np.floor((pts[:, 0] - r).min())) - 4, 0), min(int((pts[:, 0] + r).max()) + 5, S)
    Y1, X1 = max(Y1, Y0), max(X1, X0)
    u = np.full((Y1 - Y0, X1 - X0), np.inf, np.float32)
    for (x, y), ri in zip(pts[::2], r[::2]):
        y0, y1 = max(int(y - ri - 3), 0), min(int(y + ri + 4), S)
        x0, x1 = max(int(x - ri - 3), 0), min(int(x + ri + 4), S)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        w = u[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
        np.minimum(w, np.hypot(xx - x, yy - y) / ri, out=w)
    return u, (Y0, Y1, X0, X1), adult, pts


def noise_in(rng, box, scale):
    """smooth_noise(rng, (S, S), scale) over box only: the same draw, the
    same bicubic resize (PIL's box), without making the whole field."""
    y0, y1, x0, x1 = box
    n = max(S // scale, 2)
    small = Image.fromarray((rng.random((n, n)) * 255).astype(np.uint8))
    f = n / S
    img = small.resize((x1 - x0, y1 - y0), Image.BICUBIC, box=(x0 * f, y0 * f, x1 * f, y1 * f))
    return np.asarray(img, np.float32) / 255


def draw_worm(rng, img, u, box, adult):
    """Darker body, darker still at the edge (the cuticle), gut granules
    inside; multiplied in, so a worm under another one still shows."""
    y0, y1, x0, x1 = box
    b = u < 1
    uu = np.where(b, u, 1)
    gut = noise_in(rng, box, 3)
    dark = 0.35 + 0.25 * uu ** 4 + 0.25 * (uu < 0.55) * (gut - 0.5)
    dark *= 0.7 if adult else 0.55
    w = img[y0:y1, x0:x1]
    w[b] = w[b] * (1 - np.clip(dark[b], 0, 0.85))


def egg(rng, img, bits):
    x, y = rng.uniform(10, S - 10, 2)
    a, b = rng.uniform(13, 17), rng.uniform(8, 10)
    t = rng.uniform(0, np.pi)
    y0, y1, x0, x1 = max(int(y - a) - 2, 0), min(int(y + a) + 3, S), max(int(x - a) - 2, 0), min(int(x + a) + 3, S)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - x, yy - y
    q = ((dx * np.cos(t) + dy * np.sin(t)) / a) ** 2 + ((-dx * np.sin(t) + dy * np.cos(t)) / b) ** 2
    e = q < 1
    img[y0:y1, x0:x1][e] *= 1 - (0.3 + 0.25 * q[e] ** 3)
    bits[y0:y1, x0:x1][e] |= np.uint8(1 << (EGG - 1))


def speck(rng, img):
    """make_vers_celegans.speck over its box only."""
    x, y = rng.uniform(0, S, 2)
    r = rng.uniform(1.5, 4)
    y0, y1, x0, x1 = max(int(y - r) - 1, 0), min(int(y + r) + 2, S), max(int(x - r) - 1, 0), min(int(x + r) + 2, S)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y) < r
    img[y0:y1, x0:x1][d] *= rng.uniform(0.4, 0.8)


def make(rng, k=1):
    """An image and its class bits, of a field k times wider drawn at k x 512
    then reduced to 512 (k = 1: drawn at 512)."""
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.35 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.05) * (xx - 0.5)
    img = (rng.uniform(170, 215) * light).astype(np.float32)
    img *= 0.95 + 0.1 * smooth_noise(rng, (S, S), 64)          # the agar, uneven
    bits = np.zeros((S, S), np.uint8)
    lines, crossings = [], 0
    for _ in range(rng.integers(3 * k * k, 9 * k * k)):
        u, box, adult, pts = body(rng, lines)
        b = u < 1
        if b.sum() < 200:   # (almost) out of the image
            continue
        y0, y1, x0, x1 = box
        g = GAP * k         # the neighbors: the box widened by g, dilated there
        Y0, Y1, X0, X1 = max(y0 - g, 0), min(y1 + g, S), max(x0 - g, 0), min(x1 + g, S)
        wide = np.zeros((Y1 - Y0, X1 - X0), bool)
        wide[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = b
        near = binary_dilation(wide, iterations=g)
        have = int(np.bitwise_or.reduce(bits[Y0:Y1, X0:X1][near], initial=0))
        free = [c for c in WORMS if not have & (1 << (c - 1))]
        if not free:
            continue
        here = bits[y0:y1, x0:x1]
        if have & 7:
            crossings += bool(int(np.bitwise_or.reduce(here[b], initial=0)) & 7)
        c = free[rng.integers(len(free))]
        here[b] |= np.uint8(1 << (c - 1))
        draw_worm(rng, img, u, box, adult)
        lines.append(pts)
    for _ in range(rng.integers(0, 9 * k * k)):
        egg(rng, img, bits)
    for _ in range(rng.integers(3 * k * k, 15 * k * k)):
        speck(rng, img)
    if k > 1:  # reduced to 512: the image by area, each class where it covers half a pixel
        img = np.asarray(Image.fromarray(img).resize((OUT_SIZE, OUT_SIZE), Image.BOX), np.float32)
        small = np.zeros((OUT_SIZE, OUT_SIZE), np.uint8)
        for c in range(len(NAMES)):
            plane = Image.fromarray(((bits >> c) & 1).astype(np.float32))
            on = np.asarray(plane.resize((OUT_SIZE, OUT_SIZE), Image.BOX)) > 0.5
            if c + 1 in WORMS:  # the thin tip of a tail leaves stray pixels: not a worm
                lab, n = label(on)
                on &= (np.bincount(lab.ravel(), minlength=n + 1) >= 5)[lab]
            small |= on.astype(np.uint8) << c
        bits = small
    img = np.asarray(Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
                     np.float32)
    img += rng.normal(0, 4, img.shape)
    return img.clip(0, 255).astype(np.uint8), bits, len(lines), crossings


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2027
    zoom = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if zoom > 1:  # the scene drawn k times larger (make_vers_celegans' helpers too)
        global S
        S = make_vers_celegans.S = OUT_SIZE * zoom
    rng = np.random.default_rng(seed)
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(count)))
    n_worms = n_cross = 0
    for k in range(1, count + 1):
        img, bits, nw, nc = make(rng, zoom)
        Image.fromarray(img, "L").save(out / "imgs" / f"worm_{k:0{width}d}.png")
        Image.fromarray(bits, "L").save(out / "masks" / f"worm_{k:0{width}d}_mask.png")
        n_worms += nw
        n_cross += nc
    classes = [{"name": n, "color": c} for n, c in zip(NAMES, COLORS)]
    (out / "classes.json").write_text(json.dumps({"overlap": True, "classes": classes}, indent=1), encoding="utf-8")
    print(f"{count} images in {out}: {n_worms} worms, {n_cross} lying across another one"
          + (f" (a field {zoom} times wider, reduced to {OUT_SIZE} px)" if zoom > 1 else ""))


if __name__ == "__main__":
    main()
