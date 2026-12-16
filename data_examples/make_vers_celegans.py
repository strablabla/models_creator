"""Builds data_examples/training/celegans/vers_celegans/: synthetic brightfield images of
C. elegans worms, with their masks, to try a 2D U-Net.

Each image has 2 to 5 worms (adults and larvae: long tapered tubes, darker
than the background, with a darker edge and a granular gut), sometimes
crossing each other or leaving the image, on a light background with uneven
lighting and noise. Eggs (small dark ovals) and specks of dust are scattered
around: they are not in the mask, the network has to tell them apart.

    uv run data_examples/make_vers_celegans.py [count] [folder] [seed] [classes]

imgs/worm_NN.png: 512 x 512, 8-bit gray.
masks/worm_NN_mask.png: 0 / 255, the worms.

With "classes" the masks hold 3 classes instead: 1 = adult, 2 = larva,
3 = egg (0 = background; the dust is still background). data_examples/
vers_celegans_classes is made with
    10 data_examples/training/celegans/vers_celegans_classes 2026 classes
(the same images as vers_celegans).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

S = 512
OUT = Path(__file__).resolve().parent / "training" / "celegans" / "vers_celegans"


def smooth_noise(rng, shape, scale):
    """Noise with features of about `scale` px, in 0..1."""
    small = rng.random((max(shape[0] // scale, 2), max(shape[1] // scale, 2)))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, np.float32) / 255


def centerline(rng, length):
    """A smooth curve of `length` px (one point per px), the worm's body:
    its heading turns slowly, as a worm crawls in a sinusoid."""
    n = int(length)
    x, y = rng.uniform(60, S - 60, 2)
    a = rng.uniform(0, 2 * np.pi)
    amp = rng.uniform(0.01, 0.035)        # how much it bends
    wave = rng.uniform(80, 180)           # body wavelength, px
    phase = rng.uniform(0, 2 * np.pi)
    drift = rng.normal(0, 0.002)
    pts = []
    for i in range(n):
        a += amp * np.sin(2 * np.pi * i / wave + phase) + drift
        x += np.cos(a)
        y += np.sin(a)
        pts.append((x, y))
    pts = np.array(pts)
    pts -= pts.mean(0) - rng.uniform(80, S - 80, 2)   # anywhere, may leave the image a bit
    return pts


ADULT, LARVA, EGG = 1, 2, 3


def worm(rng, img, mask):
    adult = rng.random() < 0.7
    length = rng.uniform(260, 380) if adult else rng.uniform(110, 190)
    width = rng.uniform(13, 18) if adult else rng.uniform(6, 9)   # half width at the middle
    pts = centerline(rng, length)
    n = len(pts)
    s = np.linspace(0, 1, n)
    # tapered: round head, pointed tail
    r = width * np.minimum(1, np.minimum(s / 0.12, ((1 - s) / 0.35) ** 0.8))
    r = np.maximum(r, 1.2)
    # u = distance to the centerline / local half width (min over the body)
    u = np.full((S, S), np.inf, np.float32)
    for (x, y), ri in zip(pts[::2], r[::2]):
        y0, y1 = max(int(y - ri - 3), 0), min(int(y + ri + 4), S)
        x0, x1 = max(int(x - ri - 3), 0), min(int(x + ri + 4), S)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        np.minimum(u[y0:y1, x0:x1], np.hypot(xx - x, yy - y) / ri, out=u[y0:y1, x0:x1])
    body = u < 1
    if not body.any():
        return
    mask[body] = ADULT if adult else LARVA
    uu = np.where(body, u, 1)
    gut = smooth_noise(rng, (S, S), 3)
    # darker body, darker still at the edge (the cuticle), gut granules inside
    dark = 0.35 + 0.25 * uu ** 4 + 0.25 * (uu < 0.55) * (gut - 0.5)
    dark *= 0.8 if adult else 0.6
    img[body] = img[body] * (1 - np.clip(dark[body], 0, 0.9))


def egg(rng, img, mask):
    x, y = rng.uniform(10, S - 10, 2)
    a, b = rng.uniform(13, 17), rng.uniform(8, 10)
    t = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:S, 0:S]
    dx, dy = xx - x, yy - y
    q = ((dx * np.cos(t) + dy * np.sin(t)) / a) ** 2 + ((-dx * np.sin(t) + dy * np.cos(t)) / b) ** 2
    e = q < 1
    img[e] *= 1 - (0.3 + 0.25 * q[e] ** 3)
    mask[e] = EGG


def speck(rng, img):
    x, y = rng.uniform(0, S, 2)
    r = rng.uniform(1.5, 4)
    yy, xx = np.mgrid[0:S, 0:S]
    d = np.hypot(xx - x, yy - y) < r
    img[d] *= rng.uniform(0.4, 0.8)


def make(rng):
    # light background: uneven lighting (a vignette and a slope)
    yy, xx = np.mgrid[0:S, 0:S] / S
    cx, cy = rng.uniform(0.3, 0.7, 2)
    light = 1 - 0.35 * ((xx - cx) ** 2 + (yy - cy) ** 2) + rng.normal(0, 0.05) * (xx - 0.5)
    img = (rng.uniform(170, 215) * light).astype(np.float32)
    img *= 0.95 + 0.1 * smooth_noise(rng, (S, S), 64)          # the agar, uneven
    mask = np.zeros((S, S), np.uint8)
    for _ in range(rng.integers(2, 6)):
        worm(rng, img, mask)
    worms = mask > 0
    for _ in range(rng.integers(0, 9)):
        egg(rng, img, mask)
    for _ in range(rng.integers(3, 15)):
        speck(rng, img)
    img = np.asarray(Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
                     np.float32)
    img += rng.normal(0, 4, img.shape)
    # the worms: their whole bodies, also under an egg lying on them
    return img.clip(0, 255).astype(np.uint8), mask, worms


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
    classes = len(sys.argv) > 4 and sys.argv[4] == "classes"
    rng = np.random.default_rng(seed)
    (out / "imgs").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for k in range(1, count + 1):
        img, mask, worms = make(rng)
        Image.fromarray(img, "L").save(out / "imgs" / f"worm_{k:02d}.png")
        m = mask if classes else worms.astype(np.uint8) * 255
        Image.fromarray(m, "L").save(out / "masks" / f"worm_{k:02d}_mask.png")
    print(f"{count} images in {out}")


if __name__ == "__main__":
    main()
