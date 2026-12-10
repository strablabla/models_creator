"""Datasets on disk: data/datasets/<name>/imgs/<item>.png and masks/<item>.png.

Every image is stored as a 512x512 RGB PNG, every mask as a 512x512 PNG
holding 0 (background) or 255 (object).

Classes: classes.json, [{"name", "color"}, ...], names the classes 1..N of a
dataset (one class, "Object", without the file). With N >= 2 the masks hold
the class of each pixel, 0..N; 255 still counts as class 1, so the masks of a
dataset of one class stay valid when classes are added. An image of N channels (a TIFF of
2, 4, 9... channels, not RGB) is also stored as imgs/<item>.npy, (N, 512, 512)
uint8: that is what the model gets, the PNG (the channels in colors) being
what Annotation shows. All the images of a dataset have the same number of
channels.

Track labels, for the U-Net tracking: a mask given as a TIFF of T pages (one
per date) where each object has its number (0 = background, 1, 2...: the same
number at every date) is stored as masks/<item>.npy, (T, 512, 512) uint16,
beside the PNG mask (the objects of all the dates, unless a PNG mask of the
same name was given too, e.g. their whole tracks). Annotation edits the PNG
only.

to_review.json: the items whose mask is a prediction not yet checked (copied
by "-> Dataset" in Inference). Annotation removes an item from it when its mask
is marked as verified; trainings leave these items out unless asked.
"""
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512
ROOT = Path(__file__).resolve().parent.parent / "data"
DATASETS = ROOT / "datasets"
MODELS = ROOT / "models"
INFERENCE = ROOT / "inference"
for d in (DATASETS, MODELS, INFERENCE):
    d.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
PALETTE = ["#ff2d55", "#00e0ff", "#ffd23f", "#3ccf91", "#b36bff", "#ff8a00", "#4c8dff",
           "#ff5cf0", "#a8e10c", "#00b3a4", "#ff6b6b", "#c9a227"]
MAX_CLASSES = 254           # mask values 1..254 (255 is class 1)
MAX_IMPORT_CLASSES = 20     # an imported mask of more values is taken as one class (anti-aliasing, JPEG)
MAX_OVERLAP = 8             # overlapping classes: one bit each in the 8-bit mask
MASK_SUFFIXES = ("_mask", "_masks", "-mask", "_label", "_labels", "_seg", "_gt", "_annotation")
_SAFE = re.compile(r"^[^/\\:*?\"<>|]+$")


def check_name(name: str) -> str:
    """Refuse names that could leave their folder (.., slashes...)."""
    if not name or name in (".", "..") or not _SAFE.match(name) or name.strip() != name:
        raise ValueError(f"Invalid name: {name!r}")
    return name


def clean_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    stem = re.sub(r"[/\\:*?\"<>|]", "_", stem)
    return stem or "image"


def to_rgb(img: Image.Image) -> Image.Image:
    """Any PIL image (16-bit, float, palette, alpha...) to 8-bit RGB."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def to_mask(img: Image.Image) -> Image.Image:
    """Any mask image to 0/255 grayscale: every non-black pixel is the object."""
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGBA")
        arr = np.asarray(img)
        on = (arr[..., :3].max(axis=-1) > 0) & (arr[..., 3] > 0)
    else:
        arr = np.asarray(img.convert("L") if img.mode not in ("I;16", "I", "F") else img)
        on = arr > 0
    return Image.fromarray((on * 255).astype(np.uint8), mode="L")


def is_tiff(data: bytes) -> bool:
    return data[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def read_channels(data: bytes) -> np.ndarray | None:
    """A TIFF image of N channels (N >= 2, not RGB or RGBA) as (N, H, W) uint8.

    Every axis besides Y and X is a channel (C, S, but also pages: Z, T, Q...),
    so a multi-page TIFF gives one channel per page. Values that are not 8-bit
    are brought to 0..255 together (0.5 and 99.5 percentiles of all channels),
    which keeps the channels comparable. None for an image of one channel, or
    an RGB(A) one: those are read as before, as RGB."""
    if not is_tiff(data):
        return None
    import tifffile
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        series = tif.series[0]
        axes = series.axes.upper()
        rgb = tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB
        if "Y" not in axes or "X" not in axes:
            return None
        if rgb and axes.endswith("S") and series.shape[-1] in (3, 4) and len(series.shape) == 3:
            return None
        arr = series.asarray()
    arr = np.moveaxis(arr, [axes.index("Y"), axes.index("X")], [-2, -1])
    arr = arr.reshape((-1,) + arr.shape[-2:])
    if arr.shape[0] == 1:
        return None
    if arr.dtype != np.uint8:
        sample = arr.ravel()[:: max(1, arr.size // 2_000_000)].astype(np.float32)
        lo, hi = np.percentile(sample, 0.5), np.percentile(sample, 99.5)
        arr = np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return arr


def resize_channels(arr: np.ndarray, size=(SIZE, SIZE)) -> np.ndarray:
    """(N, H, W) uint8 -> (N, size) uint8, each channel resized bilinearly."""
    if arr.shape[1:] == (size[1], size[0]):
        return arr
    return np.stack([np.asarray(Image.fromarray(c).resize(size, Image.BILINEAR)) for c in arr])


def channel_colors(n: int) -> np.ndarray:
    """One color per channel, from red to violet (the order of the channels
    reads as the order of the colors, e.g. time)."""
    import colorsys
    return np.array([colorsys.hsv_to_rgb(0.8 * i / max(n - 1, 1), 1.0, 1.0) for i in range(n)], np.float32)


def composite(arr: np.ndarray) -> Image.Image:
    """What is shown of an (N, H, W) image: each channel in its color, the
    brightest one at each pixel."""
    cols = channel_colors(arr.shape[0])
    out = np.zeros(arr.shape[1:] + (3,), np.float32)
    for ch, col in zip(arr, cols):
        np.maximum(out, ch[..., None].astype(np.float32) * col, out=out)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGB")


def channels_of(d: Path) -> int | None:
    """Number of channels of the images of a dataset (or session) folder: 3
    for RGB PNGs, N for the (N, H, W) .npy beside them; None when empty."""
    first = next(iter(sorted((d / "imgs").glob("*.png"))), None) if (d / "imgs").exists() else None
    if first is None:
        return None
    npy = first.with_suffix(".npy")
    return int(np.load(npy, mmap_mode="r").shape[0]) if npy.exists() else 3


def image_array(d: Path, item: str) -> np.ndarray:
    """The image an item gives a model: (H, W, N) uint8 (N = 3 for RGB)."""
    npy = d / "imgs" / f"{item}.npy"
    if npy.exists():
        return np.ascontiguousarray(np.load(npy).transpose(1, 2, 0))
    return np.asarray(Image.open(d / "imgs" / f"{item}.png").convert("RGB"), dtype=np.uint8)


def open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def dataset_dir(name: str) -> Path:
    return DATASETS / check_name(name)


def list_datasets():
    out = []
    for d in sorted(DATASETS.iterdir()):
        if not d.is_dir():
            continue
        items = list_items(d.name)
        out.append({
            "name": d.name,
            "count": len(items),
            "annotated": sum(1 for i in items if i["annotated"]),
            "to_review": sum(1 for i in items if i["to_review"]),
            "channels": channels_of(d) or 3,
            "classes": read_classes(d),
            "overlap": read_overlap(d),
            "tracks": len(list((d / "masks").glob("*.npy"))) if (d / "masks").exists() else 0,
        })
    return out


def list_items(name: str):
    d = dataset_dir(name)
    imgs = d / "imgs"
    if not imgs.exists():
        return []
    items = []
    review = review_set(d)
    for p in sorted(imgs.glob("*.png"), key=lambda p: natural_key(p.stem)):
        m = d / "masks" / p.name
        annotated = False
        if m.exists():
            annotated = bool(np.asarray(Image.open(m)).any())
        items.append({"name": p.stem, "annotated": annotated, "to_review": p.stem in review})
    return items


# ---------------- classes ----------------

CLASSES_FILE = "classes.json"


def default_class(i: int) -> dict:
    """Class i (1-based) before the user names it."""
    return {"name": "Object" if i == 1 else f"Class {i}", "color": PALETTE[(i - 1) % len(PALETTE)]}


def _classes_file(d: Path):
    """classes.json: the list of the classes, or {"overlap": true, "classes": [...]}."""
    try:
        return json.loads((d / CLASSES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_classes(d: Path) -> list:
    data = _classes_file(d)
    if isinstance(data, dict):
        data = data.get("classes")
    if isinstance(data, list) and data:
        return data
    return [default_class(1)]


def read_overlap(d: Path) -> bool:
    """Overlapping classes: a pixel may have several. The mask then holds one
    bit per class (class k: bit k - 1, so 5 = classes 1 and 3)."""
    data = _classes_file(d)
    return isinstance(data, dict) and bool(data.get("overlap"))


def _clean_classes(classes: list) -> list:
    if not 1 <= len(classes) <= MAX_CLASSES:
        raise ValueError(f"Between 1 and {MAX_CLASSES} classes")
    out, seen = [], set()
    for i, c in enumerate(classes, 1):
        n = str(c.get("name", "")).strip() or default_class(i)["name"]
        if n.lower() in seen or n.lower() == "background":
            raise ValueError(f"Class names must be different, and not 'background': {n!r}")
        seen.add(n.lower())
        color = str(c.get("color", ""))
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            color = default_class(i)["color"]
        out.append({"name": n, "color": color.lower()})
    return out


def write_classes(d: Path, classes: list, overlap: bool | None = None) -> list:
    """Writes the classes; overlap None keeps the mode of the dataset."""
    classes = _clean_classes(classes)
    if overlap is None:
        overlap = read_overlap(d)
    if overlap and len(classes) > MAX_OVERLAP:
        raise ValueError(f"At most {MAX_OVERLAP} overlapping classes")
    tmp = d / "classes.tmp"
    tmp.write_text(json.dumps({"overlap": True, "classes": classes} if overlap else classes, indent=1),
                   encoding="utf-8")
    tmp.replace(d / CLASSES_FILE)
    return classes


def _bit_lut(fn) -> np.ndarray:
    return np.array([fn(v) for v in range(256)], dtype=np.uint8)


def _map_masks(d: Path, lut: np.ndarray):
    for p in (d / "masks").glob("*.png") if (d / "masks").exists() else []:
        m = np.asarray(Image.open(p).convert("L"))
        new = lut[m]
        if not np.array_equal(new, m):
            Image.fromarray(new, "L").save(p)


def set_overlap(name: str, on: bool) -> dict:
    """Turns the overlapping classes on (each class number becomes its bit)
    or off (a pixel of several classes keeps the last of them)."""
    d = dataset_dir(name)
    if not d.exists():
        raise FileNotFoundError(name)
    classes, was = read_classes(d), read_overlap(d)
    n = len(classes)
    if on and n > MAX_OVERLAP:
        raise ValueError(f"{n} classes: at most {MAX_OVERLAP} can overlap")
    if on != was:
        full = (1 << n) - 1
        if on:
            lut = _bit_lut(lambda v: 1 if v == 255 else 1 << (v - 1) if 0 < v <= n else 0)
        elif n == 1:
            lut = _bit_lut(lambda v: 255 if v & 1 else 0)
        else:
            lut = _bit_lut(lambda v: (v & full).bit_length())
        _map_masks(d, lut)
        if not on and n == 1 and classes[0] == default_class(1):
            (d / CLASSES_FILE).unlink(missing_ok=True)
        else:
            write_classes(d, classes, overlap=on)
    return {"classes": classes, "overlap": on}


def import_classes_file(name: str, data) -> dict:
    """The classes.json of a dropped folder: its classes (and overlap mode)
    become those of the dataset, unless the dataset already has masks drawn."""
    d = dataset_dir(name)
    if not d.exists():
        raise FileNotFoundError(name)
    overlap = isinstance(data, dict) and bool(data.get("overlap"))
    classes = data.get("classes") if isinstance(data, dict) else data
    if not isinstance(classes, list) or not classes:
        raise ValueError("classes.json: a list of classes, or {\"overlap\": true, \"classes\": [...]}")
    if any(i["annotated"] for i in list_items(name)) and (read_classes(d), read_overlap(d)) != (classes, overlap):
        raise ValueError("This dataset already has masks: its classes stay as they are (classes.json not used)")
    write_classes(d, classes, overlap=overlap)
    return {"classes": read_classes(d), "overlap": read_overlap(d)}


def set_classes(name: str, classes: list) -> list:
    """Names and colors of the classes 1..N. Their number can only grow here
    (remove_class takes one away, with its pixels); going from one class to
    several keeps the masks as they are (255 = class 1)."""
    d = dataset_dir(name)
    if not d.exists():
        raise FileNotFoundError(name)
    if len(classes) < len(read_classes(d)):
        raise ValueError("A class is removed with remove_class")
    return write_classes(d, classes)


def remove_class(name: str, k: int) -> list:
    """Removes class k (1-based): its pixels become background, the classes
    after it move down by one. Back to one class, the masks are 0 / 255."""
    d = dataset_dir(name)
    classes = read_classes(d)
    if len(classes) < 2:
        raise ValueError("A dataset keeps at least one class")
    if not 1 <= k <= len(classes):
        raise ValueError(f"No class {k}")
    n = len(classes)
    del classes[k - 1]
    if read_overlap(d):  # bit k - 1 goes, the bits above it move down
        lo = (1 << (k - 1)) - 1
        lut = _bit_lut(lambda v: (v & lo) | (((v & ((1 << n) - 1)) >> k) << (k - 1)))
        _map_masks(d, lut)
        return write_classes(d, classes)
    lut = np.arange(256, dtype=np.uint8)
    lut[255] = 1
    lut = np.where(lut == k, 0, np.where(lut > k, lut - 1, lut)).astype(np.uint8)
    if len(classes) == 1:
        lut = np.where(lut > 0, 255, 0).astype(np.uint8)
    _map_masks(d, lut)
    if len(classes) == 1 and classes[0] == default_class(1):
        (d / CLASSES_FILE).unlink(missing_ok=True)
        return classes
    return write_classes(d, classes)


def class_map(m: np.ndarray) -> np.ndarray:
    """Mask values (0..N, or 255) -> classes 0..N, uint8."""
    m = np.asarray(m, dtype=np.uint8)
    return np.where(m == 255, 1, m).astype(np.uint8)


def bits_map(m: np.ndarray, n: int) -> np.ndarray:
    """Mask values of overlapping classes -> their bits (255, one class, is 1)."""
    return (np.asarray(m, dtype=np.uint8) & ((1 << n) - 1)).astype(np.uint8)


def multi_hot(m: np.ndarray, n: int, overlap: bool) -> np.ndarray:
    """(H, W) mask -> (n, H, W) bool, one plane per class."""
    m = np.asarray(m, dtype=np.uint8)
    if overlap:
        return np.stack([(m >> k) & 1 for k in range(n)]).astype(bool)
    return np.stack([m == k + 1 for k in range(n)])


def load_mask(d: Path, item: str) -> np.ndarray:
    """The classes of an item, (512, 512) uint8 (zeros without a mask): 0..N,
    or with overlapping classes one bit per class."""
    p = d / "masks" / f"{item}.png"
    if not p.exists():
        return np.zeros((SIZE, SIZE), np.uint8)
    m = np.asarray(Image.open(p).convert("L"))
    return bits_map(m, len(read_classes(d))) if read_overlap(d) else class_map(m)


def mask_png(cls: np.ndarray, n_classes: int, overlap: bool = False) -> Image.Image:
    """The PNG of a class map in a dataset of n_classes: 0 / 255 for one class
    (as before classes), else the class numbers; with overlapping classes, the bits."""
    cls = np.asarray(cls)
    if overlap:
        return Image.fromarray(bits_map(cls, n_classes), "L")
    if n_classes <= 1:
        return Image.fromarray((cls > 0).astype(np.uint8) * 255, "L")
    if cls.size and int(cls.max()) > n_classes:
        raise ValueError(f"class {int(cls.max())} in the mask, but the dataset has {n_classes}")
    return Image.fromarray(cls.astype(np.uint8), "L")


REVIEW_FILE = "to_review.json"


def review_set(d: Path) -> set:
    try:
        return set(json.loads((d / REVIEW_FILE).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def mark_review(name: str, items, on: bool = True):
    """Puts items on the list of the masks to verify (on) or takes them off."""
    d = dataset_dir(name)
    review = review_set(d)
    for it in items:
        check_name(it)
        if on:
            if not (d / "imgs" / f"{it}.png").exists():
                raise FileNotFoundError(it)
            review.add(it)
        else:
            review.discard(it)
    path = d / REVIEW_FILE
    if not review:
        path.unlink(missing_ok=True)
        return
    tmp = d / "to_review.tmp"
    tmp.write_text(json.dumps(sorted(review, key=natural_key), indent=1), encoding="utf-8")
    tmp.replace(path)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def save_image(name: str, filename: str, data: bytes) -> str:
    d = dataset_dir(name)
    (d / "imgs").mkdir(parents=True, exist_ok=True)
    stem = clean_stem(filename)
    chans = read_channels(data)
    n = 3 if chans is None else chans.shape[0]
    have = channels_of(d)
    if have is not None and have != n and not (d / "imgs" / f"{stem}.png").exists():
        raise ValueError(f"{n} channel(s), but the images of this dataset have {have}")
    if chans is not None:
        # the channels go to the model; the PNG is what Annotation shows
        chans = resize_channels(chans)
        np.save(d / "imgs" / f"{stem}.npy", chans)
        composite(chans).save(d / "imgs" / f"{stem}.png")
        return stem
    img = to_rgb(open_image(data))
    if img.size != (SIZE, SIZE):
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
    img.save(d / "imgs" / f"{stem}.png")
    (d / "imgs" / f"{stem}.npy").unlink(missing_ok=True)
    return stem


def read_labels(data: bytes) -> np.ndarray | None:
    """A TIFF mask of T >= 2 pages (T, H, W) of object numbers, as uint16;
    None for a mask of one page."""
    if not is_tiff(data):
        return None
    import tifffile
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        series = tif.series[0]
        axes = series.axes.upper()
        if "Y" not in axes or "X" not in axes:
            return None
        arr = series.asarray()
    arr = np.moveaxis(arr, [axes.index("Y"), axes.index("X")], [-2, -1])
    arr = arr.reshape((-1,) + arr.shape[-2:])
    if arr.shape[0] == 1:
        return None
    if arr.dtype.kind == "f" or arr.min() < 0 or arr.max() > 65535:
        raise ValueError("track labels must be object numbers from 0 to 65535")
    return arr.astype(np.uint16)


def resize_labels(lab: np.ndarray, size=(SIZE, SIZE)) -> np.ndarray:
    if lab.shape[1:] == (size[1], size[0]):
        return lab
    return np.stack([np.asarray(Image.fromarray(f.astype(np.int32)).resize(size, Image.NEAREST))
                     for f in lab]).astype(np.uint16)


def labels_path(d: Path, item: str) -> Path:
    return d / "masks" / f"{item}.npy"


def save_uploaded_mask(name: str, filename: str, data: bytes) -> str:
    """Kept apart until `finalize` pairs it with its image."""
    d = dataset_dir(name)
    (d / "_masks_in").mkdir(parents=True, exist_ok=True)
    stem = clean_stem(filename)
    lab = read_labels(data)
    if lab is not None:
        lab = resize_labels(lab)
        np.save(d / "_masks_in" / f"{stem}.npy", lab)
        # the PNG of the item, unless a PNG mask is given for it
        Image.fromarray((lab.max(0) > 0).astype(np.uint8) * 255).save(d / "_masks_in" / f"{stem}.union.png")
        return stem
    raw, colored = mask_values(open_image(data))
    if raw.shape != (SIZE, SIZE):
        raw = np.asarray(Image.fromarray(raw.astype(np.int32)).resize((SIZE, SIZE), Image.NEAREST))
    # the values are read as classes in finalize, over all the masks dropped together
    np.savez_compressed(d / "_masks_in" / f"{stem}.raw.npz", raw=raw.astype(np.int32), colored=colored)
    return stem


def mask_values(img: Image.Image):
    """A dropped mask as it is: (values, colored). Values are gray levels, or
    0xRRGGBB when the mask has colors; transparent pixels are background."""
    if img.mode == "F":
        return (np.asarray(img) > 0).astype(np.int64) * 255, False
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        return np.asarray(img).astype(np.int64), False
    if img.mode in ("1", "L"):
        return np.asarray(img.convert("L")).astype(np.int64), False
    rgba = np.asarray(img.convert("RGBA")).astype(np.int64)
    r, g, b, on = rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] > 0
    if ((r == g) & (g == b)).all():
        return np.where(on, r, 0), False
    return np.where(on, (r << 16) | (g << 8) | b, 0), True


def _import_classes(d: Path, raws: dict):
    """The class maps of masks dropped together, and the classes of the
    dataset after them. Several values in the masks become classes: small
    numbers (1..20) as they are, colors (or other gray levels, up to 20) in
    increasing order, a color class taking the color. One value, or more
    than 20 (anti-aliased edges, JPEG), is one class: every non-black pixel."""
    classes = read_classes(d)
    vals, colored = set(), False
    for arr, col in raws.values():
        vals.update(np.unique(arr).tolist())
        colored |= col
    vals.discard(0)
    vals = sorted(vals)
    multi = len(vals) >= 2 and len(vals) <= MAX_IMPORT_CLASSES
    if len(vals) == 1 and not colored and 1 < vals[0] <= len(classes):
        multi = True  # masks of one class of a dataset that has several
    if not multi:
        return {k: (a > 0).astype(np.uint8) for k, (a, _) in raws.items()}, classes
    if not colored and vals[-1] <= MAX_IMPORT_CLASSES:
        lut = {v: v for v in vals}
        n = max(vals[-1], len(classes))
        new = [classes[i] if i < len(classes) else default_class(i + 1) for i in range(n)]
    else:
        hexes = [f"#{v:06x}" if colored else None for v in vals]
        if len(classes) == 1:  # the dropped classes define those of the dataset
            new = [{"name": default_class(i + 1)["name"] if i else classes[0]["name"],
                    "color": hexes[i] or default_class(i + 1)["color"]} for i in range(len(vals))]
            lut = {v: i + 1 for i, v in enumerate(vals)}
        else:  # a color already a class keeps it, the others are added
            new = list(classes)
            have = {c["color"].lower(): i + 1 for i, c in enumerate(new)}
            lut = {}
            for v, h in zip(vals, hexes):
                if h and h in have:
                    lut[v] = have[h]
                else:
                    new.append({"name": f"Class {len(new) + 1}", "color": h or default_class(len(new) + 1)["color"]})
                    lut[v] = len(new)
    if len(new) > MAX_CLASSES:
        raise ValueError(f"{len(new)} classes: at most {MAX_CLASSES}")
    table_v = np.array(sorted(lut), dtype=np.int64)
    table_c = np.array([lut[v] for v in sorted(lut)], dtype=np.uint8)
    out = {}
    for k, (a, _) in raws.items():
        idx = np.searchsorted(table_v, a)
        idx = np.clip(idx, 0, len(table_v) - 1)
        out[k] = np.where((a > 0) & (table_v[idx] == a), table_c[idx], 0).astype(np.uint8)
    return out, new


def _import_overlap(d: Path, raws: dict):
    """As _import_classes, for a dataset of overlapping classes: gray levels
    are the bits of the classes (5 = classes 1 and 3); a binary mask (0 / 255,
    or many gray levels) is class 1; colors are one class each (no overlap)."""
    classes = read_classes(d)
    vals, colored = set(), False
    for arr, col in raws.values():
        vals.update(np.unique(arr).tolist())
        colored |= col
    vals.discard(0)
    if vals and not colored and max(vals) < (1 << len(classes)):  # bits of the classes there
        return {k: a.astype(np.uint8) for k, (a, _) in raws.items()}, classes
    if not vals or (not colored and (vals == {255} or len(vals) > MAX_IMPORT_CLASSES or max(vals) > 255)):
        return {k: (a > 0).astype(np.uint8) for k, (a, _) in raws.items()}, classes
    if colored:
        maps, new = _import_classes(d, raws)
        if len(new) > MAX_OVERLAP:
            raise ValueError(f"{len(new)} classes: at most {MAX_OVERLAP} can overlap")
        return {k: np.where(c > 0, np.left_shift(1, np.maximum(c.astype(np.int32) - 1, 0)), 0).astype(np.uint8)
                for k, c in maps.items()}, new
    top = max(vals).bit_length()
    if top > MAX_OVERLAP:
        raise ValueError(f"mask values up to {max(vals)}: at most {MAX_OVERLAP} overlapping classes")
    new = list(classes) + [default_class(i) for i in range(len(classes) + 1, top + 1)]
    return {k: a.astype(np.uint8) for k, (a, _) in raws.items()}, new


def match_mask(cand: str, stems) -> str | None:
    """The image name a mask name refers to: the same name, or the name with
    _mask, _label... (or mask_ before it), ignoring case."""
    if cand in stems:
        return cand
    lower = {s.lower(): s for s in stems}
    low = cand.lower()
    for suf in MASK_SUFFIXES:
        for c in (low, low.removeprefix("mask_"), low.removeprefix("mask")):
            if c.endswith(suf) and c[: -len(suf)] in lower:
                return lower[c[: -len(suf)]]
    return lower.get(low)


def finalize(name: str):
    """Pair uploaded masks with images (same name, or name + _mask...), and
    give a black mask to every image that has none."""
    d = dataset_dir(name)
    imgs = d / "imgs"
    masks = d / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    incoming = d / "_masks_in"
    stems = {p.stem for p in imgs.glob("*.png")} if imgs.exists() else set()
    paired = orphans = 0
    if incoming.exists():
        raws = {}
        for m in incoming.glob("*.raw.npz"):
            target = match_mask(m.name[: -len(".raw.npz")], stems)
            if target:
                with np.load(m) as z:
                    raws[target] = (z["raw"].astype(np.int64), bool(z["colored"]))
            else:
                orphans += 1
        if raws:
            overlap = read_overlap(d)
            maps, classes = (_import_overlap if overlap else _import_classes)(d, raws)
            if len(classes) > 1 or (d / CLASSES_FILE).exists():
                write_classes(d, classes)
            for target, cls in maps.items():
                mask_png(cls, len(classes), overlap).save(masks / f"{target}.png")
                paired += 1
        for m in incoming.glob("*.npy"):  # track labels
            target = match_mask(m.stem, stems)
            if not target:
                orphans += 1
                continue
            shutil.move(str(m), labels_path(d, target))
            paired += 1
            png = masks / f"{target}.png"
            if not png.exists() or not np.asarray(Image.open(png)).any():
                shutil.move(str(incoming / f"{m.stem}.union.png"), png)
        shutil.rmtree(incoming, ignore_errors=True)
    created = 0
    black = Image.new("L", (SIZE, SIZE), 0)
    for s in stems:
        if not (masks / f"{s}.png").exists():
            black.save(masks / f"{s}.png")
            created += 1
    return {"paired": paired, "orphan_masks": orphans, "black_masks": created, "images": len(stems)}


def write_mask(name: str, item: str, data: bytes):
    d = dataset_dir(name)
    check_name(item)
    if not (d / "imgs" / f"{item}.png").exists():
        raise FileNotFoundError(item)
    n = len(read_classes(d))
    img = open_image(data)
    if read_overlap(d):  # one bit per class
        mask = mask_png(np.asarray(img.convert("L")), n, overlap=True)
    elif n == 1:  # every non-black pixel is the object
        mask = to_mask(img)
    else:  # gray levels = class numbers (255 = class 1)
        mask = mask_png(class_map(np.asarray(img.convert("L"))), n)
    if mask.size != (SIZE, SIZE):
        mask = mask.resize((SIZE, SIZE), Image.NEAREST)
    (d / "masks").mkdir(exist_ok=True)
    mask.save(d / "masks" / f"{item}.png")


def delete_item(name: str, item: str):
    d = dataset_dir(name)
    check_name(item)
    for sub in ("imgs", "masks"):
        (d / sub / f"{item}.png").unlink(missing_ok=True)
    (d / "imgs" / f"{item}.npy").unlink(missing_ok=True)
    labels_path(d, item).unlink(missing_ok=True)
    mark_review(name, [item], on=False)


def delete_dataset(name: str):
    shutil.rmtree(dataset_dir(name))


def rename_dataset(name: str, new: str):
    src, dst = dataset_dir(name), dataset_dir(new)
    if dst.exists():
        raise FileExistsError(new)
    src.rename(dst)


def training_seconds(meta: dict):
    """The training time of a model: recorded, or for one trained before it
    was, estimated from the times of its epochs (the first one counted as
    long as the others)."""
    if meta.get("total_seconds"):
        return float(meta["total_seconds"])
    times = [r.get("time") for r in meta.get("history") or [] if r.get("time")]
    if len(times) >= 2:
        return (times[-1] - times[0]) * len(times) / (len(times) - 1)
    return None


# ---------------- model files ----------------
# PyTorch models: <name>.pt (or .pth); TensorFlow / Keras: <name>.keras (or .h5)
# with their training information beside them in <name>.json; nnU-Net (3D):
# a folder <name>.nnunet/ (see nnunet_backend.py).
MODEL_EXTS = (".pt", ".pth", ".keras", ".h5")
NNUNET = ".nnunet"


def model_path(name: str) -> Path:
    check_name(name)
    for ext in MODEL_EXTS:
        p = MODELS / f"{name}{ext}"
        if p.exists():
            return p
    p = MODELS / f"{name}{NNUNET}"
    if (p / "plans.json").exists():
        return p
    raise FileNotFoundError(name)


def model_meta_path(name: str) -> Path:
    return MODELS / f"{check_name(name)}.json"


def list_model_files():
    return [p for p in MODELS.iterdir()
            if (p.suffix in MODEL_EXTS and ".tmp." not in p.name and ".upload." not in p.name and p.is_file())
            or (p.suffix == NNUNET and (p / "plans.json").exists())]


def remove_other_model_files(name: str, keep: Path):
    """A model name refers to one file: drop the one of the other framework."""
    for ext in MODEL_EXTS:
        p = MODELS / f"{name}{ext}"
        if p != keep:
            p.unlink(missing_ok=True)
    if keep.suffix != NNUNET:
        shutil.rmtree(MODELS / f"{name}{NNUNET}", ignore_errors=True)
    if keep.suffix in (".pt", ".pth", NNUNET):
        model_meta_path(name).unlink(missing_ok=True)


def delete_model(name: str):
    for ext in MODEL_EXTS + (".json",):
        (MODELS / f"{check_name(name)}{ext}").unlink(missing_ok=True)
    shutil.rmtree(MODELS / f"{name}{NNUNET}", ignore_errors=True)
