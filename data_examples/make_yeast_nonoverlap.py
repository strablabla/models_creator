"""One-class masks where each yeast (cell or bud) is cut off from the others.

Takes `count` images at random (seeded) from an overlapping-classes dataset (bit k of a
mask pixel = class k+1; two objects of one class never touch, so each connected component
of a class is one object). A pixel is set (255) when exactly one object covers it and no
other object lies within `gap` pixels: overlaps are removed and every object is parted from
its neighbours by a band of background. Each object keeps only its largest piece, so each
object is exactly one blob; one hidden under others (under `min_px` pixels left) is dropped.

    python make_yeast_nonoverlap.py [count] [source] [folder] [seed] [gap]
"""
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

here = Path(__file__).parent / "training" / "yeast"
count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
src = here / (sys.argv[2] if len(sys.argv) > 2 else "yeast_overlap_300imgs_training")
dst = here / (sys.argv[3] if len(sys.argv) > 3 else f"yeast_nonoverlap_{count}imgs_training")
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 100
gap = int(sys.argv[5]) if len(sys.argv) > 5 else 2
min_px = 10  # an object left with fewer pixels (almost hidden by others) is dropped

disk = np.hypot(*np.mgrid[-gap:gap + 1, -gap:gap + 1]) <= gap


def separate(m):
    """Mask 0/255 of the pixels of a single object, `gap` pixels away from any other."""
    objects = []
    for k in range(8):
        lab, n = ndimage.label(m & (1 << k) > 0)
        objects += [lab == i for i in range(1, n + 1)]
    inside = np.zeros(m.shape, np.uint8)
    near = np.zeros(m.shape, np.uint8)
    for o in objects:
        inside += o
        near += ndimage.binary_dilation(o, disk) if gap else o
    alone = (inside == 1) & (near == 1)
    out = np.zeros(m.shape, np.uint8)
    for o in objects:  # one piece per object: its largest, crumbs dropped
        lab, n = ndimage.label(o & alone)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            if sizes.max() >= min_px:
                out[lab == sizes.argmax() + 1] = 255
    return out


if __name__ == "__main__":
    imgs = sorted((src / "imgs").glob("*.png"))
    chosen = sorted(random.Random(seed).sample(imgs, count))
    (dst / "imgs").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    for img in chosen:
        shutil.copy2(img, dst / "imgs" / img.name)
        m = np.array(Image.open(src / "masks" / f"{img.stem}_mask.png"))
        Image.fromarray(separate(m), "L").save(dst / "masks" / f"{img.stem}_mask.png")
    print(f"{count} images from {src.name} -> {dst.name} (seed {seed}, gap {gap})")
