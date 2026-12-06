"""Datasets on disk: data/datasets/<name>/imgs/<item>.png and masks/<item>.png.

Every image is stored as a 512x512 RGB PNG, every mask as a 512x512 PNG
holding 0 (background) or 255 (object). An image of N channels (a TIFF of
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
    mask = to_mask(open_image(data))
    if mask.size != (SIZE, SIZE):
        mask = mask.resize((SIZE, SIZE), Image.NEAREST)
    mask.save(d / "_masks_in" / f"{stem}.png")
    return stem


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
        for m in incoming.glob("*.png"):
            if m.name.endswith(".union.png"):
                continue
            target = match_mask(m.stem, stems)
            if target:
                shutil.move(str(m), masks / f"{target}.png")
                paired += 1
            else:
                orphans += 1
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
    mask = to_mask(open_image(data))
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
