"""Loading models (PyTorch: ours, a bare state_dict or TorchScript; TensorFlow:
Keras files) and predicting masks."""
import io
import json
import threading
import uuid
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import storage
from .training import apply_torch_threads, pick_device
from .unet import UNet

_cache = {}
_lock = threading.Lock()


def _unet_from_state_dict(sd):
    first = sd["downs.0.block.0.weight"]
    base, cin = first.shape[0], first.shape[1]
    depth = len({k.split(".")[1] for k in sd if k.startswith("downs.")}) - 1
    cout = sd["head.weight"].shape[0]
    model = UNet(in_channels=cin, out_channels=cout, base=base, depth=depth)
    model.load_state_dict(sd)
    return model


class TorchRunner:
    """Prediction with a PyTorch model: 512x512xN in [0, 1] -> (H, W) bool mask
    (one output), or classes uint8 0..N (N + 1 outputs, argmax)."""

    def __init__(self, model, device):
        self.model, self.device = model.eval().to(device), device

    def __call__(self, x_hwc, threshold):
        x = torch.from_numpy(x_hwc).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x)
        if out.shape[1] == 1:
            return (torch.sigmoid(out[0, 0]) > threshold).cpu().numpy()
        return out[0].argmax(0).cpu().numpy().astype(np.uint8)

    def raw(self, x_hwc):
        """The outputs of the network, (C, H, W) float32."""
        x = torch.from_numpy(x_hwc).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.model(x)[0].float().cpu().numpy()


def load_model(path: Path):
    """Returns (runner, info). PyTorch files are read without unpickling
    objects and Keras files in safe mode, so a dropped file cannot run code."""
    key = (str(path), path.stat().st_mtime)
    with _lock:
        if key in _cache:
            return _cache[key]
    info = {"name": path.stem}
    if path.suffix in (".keras", ".h5"):
        from . import tf_backend
        runner, cfg = tf_backend.load(path)
        try:
            meta = json.loads(storage.model_meta_path(path.stem).read_text(encoding="utf-8"))
            if (meta.get("config") or {}).get("classes"):
                cfg["classes"] = meta["config"]["classes"]
                cfg["overlap"] = bool(meta["config"].get("overlap"))
        except (OSError, ValueError):
            pass
        info.update(kind="Keras model (TensorFlow)", framework="tensorflow", config=cfg)
    else:
        apply_torch_threads()
        device = pick_device()
        if zipfile.is_zipfile(path) and _is_torchscript(path):
            model = torch.jit.load(str(path), map_location=device)
            info["kind"] = "TorchScript"
        else:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
            extra = {}
            if isinstance(obj, dict) and "state_dict" in obj:
                sd = obj["state_dict"]
                info["kind"] = "U-Net (PyTorch)"
                cfg = obj.get("config") or {}
                if cfg.get("task") == "tracking":
                    extra = {k: cfg[k] for k in ("task", "frames", "window", "disp_scale")}
                    info["kind"] = "U-Net tracking (PyTorch)"
                elif cfg.get("classes"):
                    extra = {"classes": cfg["classes"], "overlap": bool(cfg.get("overlap")),
                             "groups": cfg.get("groups")}
            elif isinstance(obj, dict):
                sd = obj
                info["kind"] = "U-Net (PyTorch state_dict)"
            else:
                raise ValueError("Unknown model format")
            model = _unet_from_state_dict(sd)
            info["config"] = dict(model.config, **extra)
        info["framework"] = "pytorch"
        runner = TorchRunner(model, device)
    with _lock:
        _cache.clear()  # keep one model in memory
        _cache[key] = (runner, info)
    return runner, info


def _is_torchscript(path):
    with zipfile.ZipFile(path) as z:
        return any(n.endswith("/constants.pkl") for n in z.namelist())


def model_summary(path: Path):
    out = {"name": path.stem, "file": path.name, "size_mb": round(path.stat().st_size / 1e6, 1)}
    if path.suffix in (".keras", ".h5"):
        out["framework"] = "tensorflow"
        try:
            meta = json.loads(storage.model_meta_path(path.stem).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        cfg = meta.get("config")
    else:
        out["framework"] = "pytorch"
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
        cfg = obj.get("config") if isinstance(obj, dict) else None
    out.update(dataset=meta.get("dataset"), images=meta.get("images"), date=meta.get("date"), epoch=meta.get("epoch"),
               best=meta.get("best"), config=cfg, total_seconds=storage.training_seconds(meta), train_config=meta.get("train_config"), init_model=_started_from(meta.get("train_config") or {}))
    return out


def model_history(name: str) -> dict:
    """The record of a saved model's training: its epochs (training and
    validation metrics), its best one (the weights kept) and its settings,
    to show its curves again."""
    path = storage.model_path(name)
    if path.is_dir():  # nnU-Net
        from . import nnunet_backend
        meta = nnunet_backend.read_model_meta(path)
        cfg = dict(meta.get("train_config") or {}, framework="nnunet")
        cfg.setdefault("configuration", meta.get("configuration"))
        model_cfg = {}
    elif path.suffix in (".keras", ".h5"):
        try:
            meta = json.loads(storage.model_meta_path(path.stem).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        model_cfg = meta.get("config") or {}
        cfg = dict(meta.get("train_config") or {}, framework="tensorflow")
    else:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
        model_cfg = (obj.get("config") if isinstance(obj, dict) else None) or {}
        cfg = dict(meta.get("train_config") or {}, framework="pytorch")
    for k in ("classes", "overlap", "groups", "task"):
        if model_cfg.get(k) is not None:
            cfg.setdefault(k, model_cfg[k])
    cfg["model_name"] = path.stem if not path.is_dir() else name
    cfg.setdefault("dataset", meta.get("dataset"))
    return {"name": cfg["model_name"], "config": cfg, "history": meta.get("history") or [],
            "best": meta.get("best"), "total_seconds": storage.training_seconds(meta),
            "validation": meta.get("validation"), "date": meta.get("date")}


def mask_image(mask: np.ndarray) -> Image.Image:
    """A prediction as a PNG: 0 / 255 for a bool mask, the class numbers
    (0..N) for classes."""
    if mask.dtype == bool:
        return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    return Image.fromarray(mask.astype(np.uint8), mode="L")


def shares(mask: np.ndarray, n_overlap: int = 0) -> dict:
    """Coverage (any object) and, for classes, the share of each class (with
    overlapping classes, of each bit: their sum may pass the coverage)."""
    out = {"coverage": float((mask > 0).mean())}
    if n_overlap:
        out["class_shares"] = [float(((mask >> k) & 1).mean()) for k in range(n_overlap)]
    elif mask.dtype != bool:
        n = int(mask.max()) if mask.size else 0
        out["class_shares"] = (np.bincount(mask.ravel(), minlength=n + 1)[1:] / mask.size).tolist()
    return out


def _started_from(tc: dict):
    """The model a training started from; for a continued training, the one
    its first training started from."""
    return tc.get("started_from") if tc.get("continue") else tc.get("init_model")


def overlap_bits(runner, x_hwc, thresholds) -> np.ndarray:
    """Overlapping classes: the sigmoid of each output against the threshold
    of its class, packed as bits (class k: bit k - 1), uint8 (H, W)."""
    p = 1 / (1 + np.exp(-runner.raw(x_hwc)))
    out = np.zeros(p.shape[1:], np.uint8)
    for k, t in enumerate(thresholds):
        out |= (p[k] > t).astype(np.uint8) << k
    return out


def _run(runner, x_hwc, threshold):
    """threshold: a number, or the list of the thresholds of overlapping classes."""
    if isinstance(threshold, (list, tuple)):
        return overlap_bits(runner, x_hwc, threshold), len(threshold)
    return runner(x_hwc, threshold), 0


def predict(runner, img: Image.Image, threshold):
    """Image of any size -> mask of the same size, predicted at 512x512."""
    rgb = storage.to_rgb(img)
    small = rgb.resize((storage.SIZE, storage.SIZE), Image.BILINEAR)
    mask, n_ov = _run(runner, np.asarray(small, dtype=np.float32) / 255.0, threshold)
    m = mask_image(mask)
    if m.size != rgb.size:
        m = m.resize(rgb.size, Image.NEAREST)
    return rgb, m, shares(mask, n_ov)


def predict_channels(runner, chans: np.ndarray, threshold):
    """(N, H, W) uint8 image -> mask of size (H, W), predicted at 512x512."""
    h, w = chans.shape[1:]
    small = storage.resize_channels(chans).transpose(1, 2, 0)
    mask, n_ov = _run(runner, np.ascontiguousarray(small, dtype=np.float32) / 255.0, threshold)
    m = mask_image(mask)
    if m.size != (w, h):
        m = m.resize((w, h), Image.NEAREST)
    return m, shares(mask, n_ov)


def predict_tracking(runner, cfg: dict, chans: np.ndarray):
    """(T, H, W) uint8 image of T dates -> presence (T, S, S) in [0, 1] and
    displacements (T-1, 2, S, S) in px, at the 512x512 of the model: the
    network runs on the window of each date."""
    from .training import window
    scale = cfg.get("disp_scale", 16.0)
    img = storage.resize_channels(chans).transpose(1, 2, 0)
    outs = [runner.raw(window(img, t).astype(np.float32) / 255.0) for t in range(img.shape[2])]
    out = np.stack(outs)  # (T, 3, S, S)
    presence = 1 / (1 + np.exp(-out[:, 0]))
    return presence, out[:-1, 1:] * scale


def run_tracking(sid: str, d: Path, stem: str, runner, cfg, chans, threshold):
    """Predicts, keeps the prediction in tracks/<stem>.npz, links the objects
    (tracking.run, method unet) and draws the tracks in tracks/<stem>.png.
    Returns the mask of all the dates, the coverage and the tracking result."""
    from . import tracking
    presence, disp = predict_tracking(runner, cfg, chans)
    disp[presence[:-1][:, None].repeat(2, 1) < 0.2] = 0  # meaningless on the background; compresses
    (d / "tracks").mkdir(exist_ok=True)
    np.savez_compressed(d / "tracks" / f"{stem}.npz", presence=(presence * 255).round().astype(np.uint8),
                        disp=disp.astype(np.float16), threshold=np.float32(threshold))
    res = tracking.run(f"tk2d:{sid}~{stem}", "unet", max_dist=30.0, min_size=10, min_length=2)
    h, w = chans.shape[1:]
    trace = tracking.trace_image(res["source"])
    union = (presence > threshold).any(0)
    if trace.size != (w, h):
        trace = trace.resize((w, h), Image.NEAREST)
    trace.save(d / "tracks" / f"{stem}.png")
    mask = Image.fromarray(union.astype(np.uint8) * 255, "L")
    if mask.size != (w, h):
        mask = mask.resize((w, h), Image.NEAREST)
    return mask, float(union.mean()), res


def new_session():
    sid = uuid.uuid4().hex[:12]
    d = storage.INFERENCE / sid
    (d / "imgs").mkdir(parents=True)
    (d / "masks").mkdir()
    return sid


def model_classes(info: dict) -> list:
    """The classes a model gives: those it was trained with, else as many
    unnamed ones as its outputs say (one output: one class)."""
    cfg = info.get("config") or {}
    if cfg.get("classes"):
        return cfg["classes"]
    n = cfg.get("out_channels") or 1
    if cfg.get("overlap"):
        return [storage.default_class(i) for i in range(1, n + 1)]
    return [storage.default_class(i) for i in range(1, max(n - 1, 1) + 1)] if n > 1 else [storage.default_class(1)]


def session_classes(d: Path) -> list:
    """The classes of the last model run in a session."""
    return storage.read_classes(d)


def session_dir(sid: str) -> Path:
    if not sid.isalnum():
        raise ValueError("session")
    d = storage.INFERENCE / sid
    if not d.exists():
        raise FileNotFoundError(sid)
    return d


def run_on_files(sid: str, model_path: Path, threshold: float, files, thresholds=None):
    """thresholds: with overlapping classes, one per class (else `threshold` for all)."""
    runner, info = load_model(model_path)
    cfg = info.get("config") or {}
    want = cfg.get("in_channels")  # unknown for TorchScript
    tracking_model = cfg.get("task") == "tracking"
    d = session_dir(sid)
    classes = model_classes(info)
    overlap = bool(cfg.get("overlap")) and len(classes) > 1 and not tracking_model
    if not tracking_model:  # the masks of the session are those of this model: its classes go with them
        if len(classes) > 1:
            storage.write_classes(d, classes, overlap=overlap)
        else:
            (d / storage.CLASSES_FILE).unlink(missing_ok=True)
    (d / "groups.json").unlink(missing_ok=True)
    if overlap and cfg.get("groups"):  # interchangeable classes: their objects are separated
        (d / "groups.json").write_text(json.dumps(cfg["groups"]), encoding="utf-8")
    if overlap:
        th = list(thresholds) if thresholds and len(thresholds) == len(classes) else [threshold] * len(classes)
        threshold = [min(max(float(t), 0.0), 1.0) for t in th]
    results = []
    for filename, data in files:
        stem = storage.clean_stem(filename)
        base, n = stem, 1
        while (d / "imgs" / f"{stem}.png").exists():
            n += 1
            stem = f"{base}_{n}"
        chans = storage.read_channels(data)
        n = 3 if chans is None else chans.shape[0]
        if want and want != n and not tracking_model:
            raise ValueError(f"{filename} has {n} channel(s), the model takes {want}")
        extra = {}
        if tracking_model:
            if chans is None:
                raise ValueError(f"{filename}: a U-Net tracking model takes a TIFF of several channels, one per date")
            np.save(d / "imgs" / f"{stem}.npy", chans)
            mask, cover, res = run_tracking(sid, d, stem, runner, cfg, chans, threshold)
            shown = storage.composite(chans)
            extra = {"tracks": len(res["tracks"]), "source": res["source"], "coverage": cover}
        elif chans is not None:
            mask, extra = predict_channels(runner, chans, threshold)
            np.save(d / "imgs" / f"{stem}.npy", chans)
            shown = storage.composite(chans)
        else:
            shown, mask, extra = predict(runner, storage.open_image(data), threshold)
        if len(classes) > 1 and not tracking_model:
            extra["classes"] = classes
            if overlap:
                extra["overlap"] = True
                extra["groups"] = cfg.get("groups")
        shown.save(d / "imgs" / f"{stem}.png")
        mask.save(d / "masks" / f"{stem}.png")
        results.append({"name": stem, "width": shown.width, "height": shown.height,
                        "channels": n, **extra})
    return results


def zip_session(sid: str) -> bytes:
    d = session_dir(sid)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("imgs", "masks", "tracks", "instances", "combined"):
            for p in sorted((d / sub).glob("*.png")) if (d / sub).exists() else []:
                z.write(p, f"{sub}/{p.name}")
        for f in ("instances.csv", "combined.csv"):
            if (d / f).exists():
                z.write(d / f, f)
    return buf.getvalue()


# ---------------- separating the objects (overlapping classes) ----------------

def _session_planes(d: Path):
    """The classes of a session's masks, and its masks one after the other:
    (mask path, its size, (N, 512, 512) bool planes, one per class)."""
    if (d / "tracks").exists() and any((d / "tracks").iterdir()):
        raise ValueError("The objects of a tracking model are its tracks")
    from . import instances
    overlap = storage.read_overlap(d)
    classes = storage.read_classes(d)

    def each():
        for p in sorted((d / "masks").glob("*.png")):
            m = Image.open(p)
            small = np.asarray(m.convert("L").resize((storage.SIZE, storage.SIZE), Image.NEAREST))
            yield p, m.size, instances.planes_of(small, len(classes), overlap)
    return classes, each()


def _session_groups(d: Path, classes: list) -> list:
    from . import instances
    try:
        return instances.parse_groups(json.loads((d / "groups.json").read_text(encoding="utf-8")), len(classes))
    except (OSError, ValueError):
        return []


def separate_session(sid: str, min_size: int = 30, method: str = "channels") -> dict:
    """The objects of every predicted mask of a session: with method
    "channels" the connected components of each class (separate objects with
    interchangeable classes), with "shapes" touching objects split by shape
    (watershed + circle, any model). instances/<item>.png shows them, each in
    its color, and instances.csv lists them."""
    import csv
    from . import instances
    if method not in instances.METHODS:
        raise ValueError(f"method: one of {', '.join(instances.METHODS)}")
    d = session_dir(sid)
    classes, items = _session_planes(d)
    groups = _session_groups(d, classes)
    (d / "instances").mkdir(exist_ok=True)
    out, rows = {}, []
    for p, size, planes in items:
        objs = instances.objects(planes, groups, min_size=min_size, method=method)
        masks = [o[0] for o in objs]
        pic = Image.fromarray(instances.picture(masks, planes.shape[1:]), "RGBA")
        if pic.size != size:
            pic = pic.resize(size, Image.NEAREST)
        pic.save(d / "instances" / p.name)
        sx, sy = size[0] / storage.SIZE, size[1] / storage.SIZE
        n_over = 0
        for k, (mk, c, g) in enumerate(objs):
            ys, xs = np.nonzero(mk)
            over = [j + 1 for j, o in enumerate(masks) if j != k and (o & mk).any()]
            n_over += bool(over)
            rows.append({"image": p.stem, "id": k + 1, "class": classes[c]["name"],
                         "area_px": round(int(mk.sum()) * sx * sy), "x": round(float(xs.mean()) * sx, 1),
                         "y": round(float(ys.mean()) * sy, 1), "overlaps": " ".join(map(str, over))})
        out[p.stem] = {"objects": len(objs), "overlapping": n_over}
    with open(d / "instances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image", "id", "class", "area_px", "x", "y", "overlaps"])
        w.writeheader()
        w.writerows(rows)
    return out


def combine_sessions(sid_a: str, sid_b: str, min_size: int = 30, method: str = "channels") -> dict:
    """The objects of model A (session A, separated by `method`) corrected by
    model B (session B, the same images): a model of the parts of objects that
    no other covers, one blob per object (instances.correct). Saved in session
    A: combined/<item>.png shows them, each in its color, and combined.csv
    lists them."""
    import csv
    from . import instances
    if method not in instances.METHODS:
        raise ValueError(f"method: one of {', '.join(instances.METHODS)}")
    da, db = session_dir(sid_a), session_dir(sid_b)
    classes, items = _session_planes(da)
    groups = _session_groups(da, classes)
    _, items_b = _session_planes(db)
    fg_b = {p.stem: planes.any(axis=0) for p, _, planes in items_b}
    (da / "combined").mkdir(exist_ok=True)
    out, rows = {}, []
    for p, size, planes in items:
        objs = instances.objects(planes, groups, min_size=min_size, method=method)
        b = fg_b.get(p.stem)
        if b is None:
            raise ValueError(f"{p.stem}: not predicted by model B")
        kept, n_b, joined = instances.correct([o[0] for o in objs], b, min_size)
        masks = [m for m, _ in kept]
        pic = Image.fromarray(instances.picture(masks, planes.shape[1:]), "RGBA")
        if pic.size != size:
            pic = pic.resize(size, Image.NEAREST)
        pic.save(da / "combined" / p.name)
        sx, sy = size[0] / storage.SIZE, size[1] / storage.SIZE
        for i, (mk, k) in enumerate(kept):
            ys, xs = np.nonzero(mk)
            rows.append({"image": p.stem, "id": i + 1, "class": "new (B)" if k is None else classes[objs[k][1]]["name"],
                         "area_px": round(int(mk.sum()) * sx * sy), "x": round(float(xs.mean()) * sx, 1),
                         "y": round(float(ys.mean()) * sy, 1)})
        added = sum(1 for _, k in kept if k is None)
        out[p.stem] = {"objects": len(kept), "a": len(objs), "b": n_b, "joined": joined, "added": added}
    with open(da / "combined.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image", "id", "class", "area_px", "x", "y"])
        w.writeheader()
        w.writerows(rows)
    return out
