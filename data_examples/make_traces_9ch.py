"""Builds data_examples/training/traces_9ch/: images of 9 channels, each channel a date
t = 0..8, with disks moving in the plane from one channel to the next; the
mask of an image is the track of each disk, the area it sweeps from t = 0 to
t = 8. Blobs seen in one channel only (noise, a cell passing by) are not in
the mask: the network has to look at all the channels to find the tracks.

    uv run data_examples/make_traces_9ch.py [count]

imgs/trace_NN.tif: ImageJ TIFF, axes CYX, 9 x 512 x 512, uint8 (compressed).
masks/trace_NN.png: 0 / 255, the tracks (for a classic U-Net).
masks/trace_NN.tif: the track labels (for the U-Net tracking), TYX, 9 x 512 x
  512, uint8: at each date, each disk with its number (1, 2...), the same at
  every date; where two disks overlap, the one drawn last.

    uv run data_examples/make_traces_9ch.py [count] [folder] [prefix] [seed]

makes the test images of data_examples/tests/traces_9ch_test with
    6 data_examples/tests/traces_9ch_test test 12345
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

S, T = 512, 9
OUT = Path(__file__).resolve().parent / "training" / "traces_9ch"


def disk(img, x, y, r, value):
    y0, y1 = max(int(y - r - 2), 0), min(int(y + r + 3), S)
    x0, x1 = max(int(x - r - 2), 0), min(int(x + r + 3), S)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # soft edge, 1 px wide
    a = np.clip(r + 0.5 - np.hypot(xx - x, yy - y), 0, 1)
    np.maximum(img[y0:y1, x0:x1], a * value, out=img[y0:y1, x0:x1])


def path(rng, r):
    """Positions at t = 0..8: a constant velocity and a small acceleration,
    the whole path inside the image."""
    while True:
        p0 = rng.uniform(r + 8, S - r - 8, 2)
        ang = rng.uniform(0, 2 * np.pi)
        v = rng.uniform(10, 26) * np.array([np.cos(ang), np.sin(ang)])
        a = rng.normal(0, 1.2, 2)
        t = np.arange(T)[:, None]
        pts = p0 + v * t + 0.5 * a * t ** 2
        if (pts >= r + 4).all() and (pts <= S - r - 4).all():
            return pts


def sweep(mask, pts, r):
    """The track: the disk drawn at every pixel step between the positions."""
    for a, b in zip(pts[:-1], pts[1:]):
        n = int(np.ceil(np.hypot(*(b - a)))) + 1
        for k in np.linspace(0, 1, n):
            p = a + (b - a) * k
            disk(mask, p[0], p[1], r, 1.0)


def make(i, rng, prefix="trace"):
    chans = np.zeros((T, S, S), np.float32)
    mask = np.zeros((S, S), np.float32)
    labels = np.zeros((T, S, S), np.uint8)
    for k in range(1, rng.integers(2, 6) + 1):  # moving disks
        r = rng.uniform(8, 16)
        pts = path(rng, r)
        level = rng.uniform(150, 255)
        for t, (x, y) in enumerate(pts):
            disk(chans[t], x, y, r, level * rng.uniform(0.85, 1.0))
            one = np.zeros((S, S), np.float32)
            disk(one, x, y, r, 1.0)
            labels[t][one > 0.5] = k
        sweep(mask, pts, r)
    for _ in range(rng.integers(0, 4)):  # blobs of one channel only
        r = rng.uniform(6, 14)
        disk(chans[rng.integers(T)], *rng.uniform(r, S - r, 2), r, rng.uniform(120, 230))
    # a dim, smooth background, a little different at each date
    yy, xx = np.mgrid[0:S, 0:S] / S
    for t in range(T):
        chans[t] = np.maximum(chans[t], 20 + 15 * (xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1) + 1))
    name = f"{prefix}_{i:02d}"
    tifffile.imwrite(OUT / "imgs" / f"{name}.tif", chans.round().astype(np.uint8), imagej=True,
                     metadata={"axes": "CYX"}, compression="zlib")
    Image.fromarray((mask > 0.5).astype(np.uint8) * 255).save(OUT / "masks" / f"{name}.png", optimize=True)
    tifffile.imwrite(OUT / "masks" / f"{name}.tif", labels, imagej=True, metadata={"axes": "TYX"},
                     compression="zlib")


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    if len(sys.argv) > 2:
        OUT = Path(sys.argv[2]).resolve()
    prefix = sys.argv[3] if len(sys.argv) > 3 else "trace"
    for sub in ("imgs", "masks"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 9)
    for i in range(1, count + 1):
        make(i, rng, prefix)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{count} images in {OUT} ({size / 1e6:.1f} MB)")
