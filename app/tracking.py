"""Tracking the objects of a sequence of masks (2D images or 3D volumes in name
order, each one a time point).

The objects of each frame are the connected components of its mask (one class
of the labels, or all of them). They are linked from frame to frame by one of
three methods:

- nearest: nearest neighbours, greedily: the closest pair (track, object) is
  linked first, then the next closest among those left, and so on;
- hungarian: the assignment that links the most objects with the smallest sum
  of squared distances (Hungarian algorithm, scipy's linear_sum_assignment);
- kalman: a Kalman filter with constant velocity per track predicts where its
  object will be; predictions and objects are then paired by the Hungarian
  algorithm;
- unet: for the output of a U-Net tracking model (an image of T dates): the
  network gives, on the pixels of each object at t, its displacement to t + 1;
  each track goes where its displacement points (see link_unet);
- labels: the track labels of a dataset image, as they are (to check or
  correct them).

Distances are in pixels (Z in X pixels, from the spacing). A track may miss up
to max_gap frames; an object linked to no track starts a new one.

Sources are inference sessions (2D and 3D), datasets (their masks), the
images predicted by a U-Net tracking model (kind tk2d, one frame per date), and
the images of N channels of a dataset, one date per channel (kind ch2d: the
objects of date t are the pixels of channel t above its Otsu threshold, inside
the PNG mask when it is not empty; or the track labels). The result of a source
is kept in data/processing/tracking/<kind>_<id>/: result.json, and for each
frame the components (uint16, projected along Z in 3D) that the overlay colors
by track.

Correction (2D): the tracks of a result can be corrected by hand (edit: swap two
tracks from a date on, join, cut, untrack an object, delete a track; undo),
then saved as track labels in a dataset (save_labels), to train a U-Net tracking
model. ids[t][i], the track of each object, is what the edits change.
"""
import colorsys
import csv
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from . import nnunet_backend, storage, volumes

OUT = storage.ROOT / "processing" / "tracking"
OUT.mkdir(parents=True, exist_ok=True)

KINDS = {
    "inf2d": "Inference 2D",
    "inf3d": "Inference 3D",
    "ds2d": "Dataset 2D",
    "ds3d": "Dataset 3D",
    "tk2d": "U-Net tracking",
    "ch2d": "Dataset · dates as channels",
}
METHODS = ("nearest", "hungarian", "kalman", "unet", "labels")
HISTORY = 50  # undo steps kept


# ---------------- sources ----------------

def _tk_split(sid: str) -> tuple[str, str]:
    """tk2d ids are <session>~<image>, ch2d ids <dataset>~<image>."""
    sess, _, item = sid.partition("~")
    return sess, storage.check_name(item)


def _tk_pred(sid: str) -> dict:
    """What a U-Net tracking model predicted for an image: presence (T, S, S)
    uint8 (probability x 255), disp (T-1, 2, S, S) in px, threshold."""
    from .inference import session_dir
    sess, item = _tk_split(sid)
    p = session_dir(sess) / "tracks" / f"{item}.npz"
    if not p.exists():
        raise FileNotFoundError(sid)
    with np.load(p) as z:
        return {"presence": z["presence"], "disp": z["disp"].astype(np.float32), "threshold": float(z["threshold"])}


def _ch_masks(d: Path, item: str) -> list:
    """The objects of each date of a dataset image of N channels: the pixels
    of the channel above its Otsu threshold, inside the PNG mask if it is not
    empty (the objects of all the dates, drawn in Annotation)."""
    from skimage.filters import threshold_otsu
    chans = np.load(d / "imgs" / f"{item}.npy")
    png = d / "masks" / f"{item}.png"
    roi = np.asarray(Image.open(png).convert("L")) > 127 if png.exists() else None
    if roi is not None and (not roi.any() or roi.shape != chans.shape[1:]):
        roi = None
    out = []
    for c in chans:
        m = c > threshold_otsu(c) if c.max() > c.min() else np.zeros(c.shape, bool)
        out.append(m & roi if roi is not None else m)
    return out


def _source_dir(kind: str, sid: str) -> Path:
    if kind == "ch2d":
        d = storage.dataset_dir(_tk_split(sid)[0])
        if not (d / "imgs" / f"{_tk_split(sid)[1]}.npy").exists():
            raise FileNotFoundError(sid)
        return d
    if kind == "tk2d":
        from .inference import session_dir
        return session_dir(_tk_split(sid)[0])
    if kind == "inf2d":
        from .inference import session_dir
        return session_dir(sid)
    if kind == "inf3d":
        return nnunet_backend.session_dir(sid)
    d =storage.dataset_dir(sid) if kind == "ds2d" else volumes.dataset_dir(sid)
    if not d.exists():
        raise FileNotFoundError(sid)
    return d


def _frames(kind: str, d: Path, sid: str = "") -> list[str]:
    """Names of the frames that have a mask, in natural name order."""
    if kind == "tk2d":
        with np.load(d / "tracks" / f"{_tk_split(sid)[1]}.npz") as z:
            return [f"t={t}" for t in range(z["presence"].shape[0])]
    if kind == "ch2d":
        return [f"t={t}" for t in range(np.load(d / "imgs" / f"{_tk_split(sid)[1]}.npy", mmap_mode="r").shape[0])]
    if kind in ("inf2d", "ds2d"):
        return [p.stem for p in sorted((d / "imgs").glob("*.png"), key=lambda p: storage.natural_key(p.stem))
                if (d / "masks" / p.name).exists()]
    return [p.stem for p in sorted((d / "imgs").glob("*.npy"), key=lambda p: storage.natural_key(p.stem))
            if (d / "labels" / p.name).exists()]


def list_sources() -> list[dict]:
    out = []
    roots = [("inf2d", storage.INFERENCE), ("inf3d", nnunet_backend.INFERENCE3D),
             ("ds2d", storage.DATASETS), ("ds3d", volumes.VOLUMES)]
    for kind, root in roots:
        for d in root.iterdir():
            if not d.is_dir():
                continue
            frames = _frames(kind, d)
            if len(frames) < 2:
                continue
            classes = volumes.read_meta(d)["classes"] if kind in ("inf3d", "ds3d") else []
            mtime = max((p.stat().st_mtime for p in (d / ("masks" if kind[-2:] == "2d" else "labels")).iterdir()),
                        default=d.stat().st_mtime)
            out.append({"id": f"{kind}:{d.name}", "kind": kind, "kind_name": KINDS[kind], "name": d.name,
                        "frames": len(frames), "first": frames[0], "last": frames[-1], "classes": classes,
                        "dims": 3 if kind[-2:] == "3d" else 2, "mtime": mtime,
                        "tracked": (_result_dir(kind, d.name) / "result.json").exists()})
    for d in storage.INFERENCE.iterdir():  # images predicted by a U-Net tracking model
        for p in sorted((d / "tracks").glob("*.npz")) if (d / "tracks").exists() else []:
            sid = f"{d.name}~{p.stem}"
            frames = _frames("tk2d", d, sid)
            out.append({"id": f"tk2d:{sid}", "kind": "tk2d", "kind_name": KINDS["tk2d"], "name": p.stem,
                        "session": d.name, "frames": len(frames), "first": frames[0], "last": frames[-1],
                        "classes": [], "dims": 2, "mtime": p.stat().st_mtime,
                        "tracked": (_result_dir("tk2d", sid) / "result.json").exists()})
    for d in storage.DATASETS.iterdir():  # images of N channels, one date per channel
        if not d.is_dir() or (storage.channels_of(d) or 3) < 2:
            continue
        for p in sorted((d / "imgs").glob("*.npy"), key=lambda p: storage.natural_key(p.stem)):
            sid = f"{d.name}~{p.stem}"
            n = int(np.load(p, mmap_mode="r").shape[0])
            lab = storage.labels_path(d, p.stem)
            out.append({"id": f"ch2d:{sid}", "kind": "ch2d", "kind_name": KINDS["ch2d"], "name": f"{d.name} › {p.stem}",
                        "dataset": d.name, "item": p.stem, "frames": n, "first": "t=0", "last": f"t={n - 1}",
                        "classes": [], "dims": 2, "labels": lab.exists(),
                        "mtime": max(p.stat().st_mtime, lab.stat().st_mtime if lab.exists() else 0),
                        "tracked": (_result_dir("ch2d", sid) / "result.json").exists()})
    out.sort(key=lambda s: -s["mtime"])
    return out


def _parse(source: str) -> tuple[str, str]:
    kind, _, sid = source.partition(":")
    if kind not in KINDS or not sid:
        raise ValueError(f"Unknown source {source!r}")
    return kind, storage.check_name(sid)


def _result_dir(kind: str, sid: str) -> Path:
    return OUT / f"{kind}_{sid}"


def _load_mask(kind: str, d: Path, name: str, cls: int) -> np.ndarray:
    if kind in ("inf2d", "ds2d"):
        return np.asarray(Image.open(d / "masks" / f"{name}.png").convert("L")) > 127
    lab = np.load(d / "labels" / f"{name}.npy")
    return lab == cls if cls else lab > 0


def _spacing(kind: str, d: Path, name: str):
    if kind in ("inf2d", "ds2d", "tk2d", "ch2d"):
        return None
    return volumes.read_meta(d)["items"].get(name, {}).get("spacing", [1.0, 1.0, 1.0])


# ---------------- detection ----------------

def detect(mask: np.ndarray, min_size: int = 1, spacing=None):
    """Connected components of a 2D (Y, X) or 3D (Z, Y, X) mask.

    Returns (components, positions, sizes): the components relabelled 1..n
    (those smaller than min_size removed), their centroids as (x, y[, z])
    with z in X pixels, and their sizes in pixels / voxels."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab.astype(np.uint16), np.zeros((0, mask.ndim)), np.zeros(0, int)
    sizes = np.bincount(lab.ravel())
    keep = np.flatnonzero(sizes >= max(1, min_size))
    keep = keep[keep > 0]
    remap = np.zeros(n + 1, np.uint16)
    remap[keep] = np.arange(1, len(keep) + 1)
    comps = remap[lab]
    if not len(keep):
        return comps, np.zeros((0, mask.ndim)), np.zeros(0, int)
    com = np.array(ndimage.center_of_mass(mask, lab, keep), dtype=float).reshape(len(keep), mask.ndim)
    pos = com[:, ::-1].copy()  # (z,) y, x -> x, y (, z)
    if mask.ndim == 3 and spacing:
        pos[:, 2] *= spacing[0] / spacing[2]
    return comps, pos, sizes[keep]


# ---------------- linking ----------------

def _pairs_greedy(cost: np.ndarray, max_cost: float):
    rows, cols = np.nonzero(cost <= max_cost)
    order = np.argsort(cost[rows, cols], kind="stable")
    used_r, used_c, out = set(), set(), []
    for k in order:
        r, c = rows[k], cols[k]
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            out.append((r, c))
    return out


def _pairs_hungarian(cost: np.ndarray, max_cost: float):
    """Most pairs under max_cost, then the smallest sum of costs."""
    if cost.size == 0:
        return []
    big = max_cost * (cost.shape[0] + cost.shape[1] + 1) + 1.0
    c = np.where(cost <= max_cost, cost, big)
    rows, cols = linear_sum_assignment(c)
    return [(r, k) for r, k in zip(rows, cols) if cost[r, k] <= max_cost]


class _Kalman:
    """Constant velocity model, state (position, velocity), one frame per step."""

    def __init__(self, z, q, r, v0):
        d = len(z)
        self.d = d
        self.x = np.concatenate([z, np.zeros(d)])
        self.P = np.diag([r] * d + [v0] * d).astype(float)
        I = np.eye(d)
        self.F = np.block([[I, I], [np.zeros((d, d)), I]])
        self.H = np.hstack([I, np.zeros((d, d))])
        self.Q = q * np.block([[I / 4, I / 2], [I / 2, I]])  # white acceleration, dt = 1
        self.R = r * I

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(2 * self.d) - K @ self.H) @ self.P

    @property
    def pos(self):
        return self.x[: self.d]


def link(points: list, method: str = "hungarian", max_dist: float = 30.0, max_gap: int = 0,
         sigma_acc: float = 2.0, sigma_meas: float = 2.0):
    """points[t] = (n_t, D) positions. Returns the tracks as lists of
    (t, index[, filtered position]), in order of start."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    tracks = []  # {"obs": [...], "last": t, "pos": vec, "kf": _Kalman}
    for t, P in enumerate(points):
        P = np.asarray(P, float)
        active = [k for k, tr in enumerate(tracks) if t - tr["last"] - 1 <= max_gap]
        if method == "kalman":
            for k in active:
                tracks[k]["kf"].predict()
            ref = [tracks[k]["kf"].pos for k in active]
        else:
            ref = [tracks[k]["pos"] for k in active]
        if active and len(P):
            R = np.asarray(ref)
            d2 = ((R[:, None, :] - P[None, :, :]) ** 2).sum(-1)
            pairs = (_pairs_greedy if method == "nearest" else _pairs_hungarian)(d2, max_dist ** 2)
        else:
            pairs = []
        taken = set()
        for a, i in pairs:
            tr = tracks[active[a]]
            tr["last"], tr["pos"] = t, P[i]
            if method == "kalman":
                tr["kf"].update(P[i])
                tr["obs"].append((t, int(i), tr["kf"].pos.copy()))
            else:
                tr["obs"].append((t, int(i)))
            taken.add(int(i))
        for i in range(len(P)):
            if i in taken:
                continue
            tr = {"obs": [], "last": t, "pos": P[i]}
            if method == "kalman":
                tr["kf"] = _Kalman(P[i], sigma_acc ** 2, sigma_meas ** 2, (max_dist / 2) ** 2)
                tr["obs"].append((t, i, P[i].copy()))
            else:
                tr["obs"].append((t, i))
            tracks.append(tr)
    return [tr["obs"] for tr in tracks]


def link_unet(masks: list, disp: np.ndarray, min_size: int = 1, max_dist: float = 30.0):
    """Linking with the displacements predicted by a U-Net tracking model.

    masks[t]: (H, W) bool, where the objects are at t; disp: (T-1, 2, H, W),
    the move (dx, dy) in px from t to t + 1 given on the pixels of each object.

    The position of a track at t, plus the mean displacement of its pixels,
    is where it should be at t + 1. The tracks whose predicted point falls in
    an object of t + 1 go to it; the others go, by the Hungarian algorithm, to
    a free object closer than max_dist, or end. When several tracks go to the
    same object (two objects touching, crossing), it is shared: each pixel to
    the nearest predicted point, and each track keeps its predicted position.
    An object no track goes to starts a new one.

    Returns (components, points, sizes, tracks) like detect() and link() for
    each frame, the shared objects split in their parts."""
    H, W = masks[0].shape
    tracks, pred = [], {}  # pred: track -> predicted (x, y) at the current frame
    comps_l, points, sizes = [], [], []
    for t, mask in enumerate(masks):
        lab, pos, sz = detect(mask, min_size)
        n = len(pos)
        owners = [[] for _ in range(n)]
        left = []
        for k, p in pred.items():
            xi, yi = int(round(p[0])), int(round(p[1]))
            c = int(lab[yi, xi]) if 0 <= xi < W and 0 <= yi < H else 0
            (owners[c - 1].append(k) if c else left.append(k))
        free = [i for i in range(n) if not owners[i]]
        if left and free:
            P, Q = np.array([pred[k] for k in left]), pos[free]
            for a, b in _pairs_hungarian(((P[:, None] - Q[None]) ** 2).sum(-1), max_dist ** 2):
                owners[free[b]].append(left[a])
        out = np.zeros(lab.shape, np.uint16)
        new_pos, new_sz, owner_of = [], [], []
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None:
                continue
            sub = lab[sl] == i + 1
            if len(owners[i]) <= 1:
                out[sl][sub] = len(new_pos) + 1
                new_pos.append(pos[i])
                new_sz.append(int(sz[i]))
                owner_of.append(owners[i][0] if owners[i] else None)
                continue
            yy, xx = np.nonzero(sub)
            yy, xx = yy + sl[0].start, xx + sl[1].start
            P = np.array([pred[k] for k in owners[i]])
            near = np.argmin((xx[:, None] - P[None, :, 0]) ** 2 + (yy[:, None] - P[None, :, 1]) ** 2, axis=1)
            for j, k in enumerate(owners[i]):
                m = near == j
                if not m.any():
                    continue  # its point lies outside, nearer the others: the track ends
                out[yy[m], xx[m]] = len(new_pos) + 1
                new_pos.append(P[j].copy())
                new_sz.append(int(m.sum()))
                owner_of.append(k)
        for j, k in enumerate(owner_of):
            if k is None:
                owner_of[j] = len(tracks)
                tracks.append([])
            tracks[owner_of[j]].append((t, j))
        pos_t = np.array(new_pos, float).reshape(-1, 2)
        comps_l.append(out)
        points.append(pos_t)
        sizes.append(np.array(new_sz, int))
        pred = {}
        if t < len(masks) - 1 and len(pos_t):
            idx = np.arange(1, len(pos_t) + 1)
            dx = np.asarray(ndimage.mean(disp[t, 0], out, idx))
            dy = np.asarray(ndimage.mean(disp[t, 1], out, idx))
            pred = {k: pos_t[j] + (dx[j], dy[j]) for j, k in enumerate(owner_of)}
    return comps_l, points, sizes, tracks


def from_labels(lab: np.ndarray):
    """Track labels (T, H, W), one number per object, as (components, points,
    sizes, tracks) like link_unet: each number is an object at each date it is
    on, and a track. A track entry is (t, index, None, number)."""
    comps_l, points, sizes, by_id = [], [], [], {}
    for t, f in enumerate(lab):
        vals = np.unique(f)
        vals = vals[vals > 0]
        lut = np.zeros(int(f.max()) + 1, np.uint16)
        lut[vals] = np.arange(1, len(vals) + 1)
        comps = lut[f]
        comps_l.append(comps)
        if len(vals):
            com = np.array(ndimage.center_of_mass(np.ones(f.shape), comps, np.arange(1, len(vals) + 1)), float)
            points.append(com.reshape(-1, 2)[:, ::-1].copy())
            sizes.append(np.bincount(comps.ravel(), minlength=len(vals) + 1)[1:])
        else:
            points.append(np.zeros((0, 2)))
            sizes.append(np.zeros(0, int))
        for i, v in enumerate(vals):
            by_id.setdefault(int(v), []).append((t, i, None, int(v)))
    return comps_l, points, sizes, [by_id[k] for k in sorted(by_id)]


# ---------------- running on a source ----------------

def _track(tid: int, pts: list) -> dict:
    """A track and its measures from its points (in order of date)."""
    xyz = np.array([[p["x"], p["y"], p.get("z", 0.0)] for p in pts])
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    dur = pts[-1]["t"] - pts[0]["t"]
    return {"id": tid, "start": pts[0]["t"], "end": pts[-1]["t"], "n": len(pts),
            "path": float(steps.sum()), "net": float(np.linalg.norm(xyz[-1] - xyz[0])),
            "speed": float(steps.sum() / dur) if dur else 0.0,
            "color": "#%02x%02x%02x" % color(tid), "points": pts}


def color(track_id: int) -> tuple[int, int, int]:
    """Same color as trackColor() in processing.js: hsl(id * 137.5°, 75%, 55%)."""
    h = (track_id * 137.508) % 360 / 360
    r, g, b = colorsys.hls_to_rgb(h, 0.55, 0.75)
    return round(r * 255), round(g * 255), round(b * 255)


def run(source: str, method: str = "hungarian", max_dist: float = 30.0, max_gap: int = 0,
        min_size: int = 10, min_length: int = 2, cls: int = 0,
        sigma_acc: float = 2.0, sigma_meas: float = 2.0) -> dict:
    kind, sid = _parse(source)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if method == "unet" and kind != "tk2d":
        raise ValueError("The U-Net method needs an image predicted by a U-Net tracking model")
    if method == "labels" and kind != "ch2d":
        raise ValueError("The labels method is for the images of a dataset that have track labels")
    if max_dist <= 0:
        raise ValueError("The maximum distance must be positive")
    d = _source_dir(kind, sid)
    frames = _frames(kind, d, sid)
    if len(frames) < 2:
        raise ValueError("Tracking needs at least two frames with a mask")
    out = _result_dir(kind, sid)
    saved_to = None  # where corrected tracks were saved: saving again goes there
    if (out / "result.json").exists():
        saved_to = json.loads((out / "result.json").read_text(encoding="utf-8")).get("saved_to")
    shutil.rmtree(out, ignore_errors=True)
    (out / "comps").mkdir(parents=True)
    t0 = time.time()
    points, sizes, shapes = [], [], []
    if kind == "tk2d":
        pred = _tk_pred(sid)
        masks = list(pred["presence"] > pred["threshold"] * 255)
    if kind == "ch2d" and method != "labels":
        masks = _ch_masks(d, _tk_split(sid)[1])
    if method == "labels":
        lp = storage.labels_path(d, _tk_split(sid)[1])
        if not lp.exists():
            raise ValueError("This image has no track labels")
        comps_l, points, sizes, obs = from_labels(np.load(lp))
        for t, comps in enumerate(comps_l):
            np.save(out / "comps" / f"{t}.npy", comps)
            shapes.append(list(comps.shape))
    elif method == "unet":
        comps_l, points, sizes, obs = link_unet(masks, pred["disp"], min_size, max_dist)
        for t, comps in enumerate(comps_l):
            np.save(out / "comps" / f"{t}.npy", comps)
            shapes.append(list(comps.shape))
    else:
        for t, name in enumerate(frames):
            mask = masks[t] if kind in ("tk2d", "ch2d") else _load_mask(kind, d, name, cls)
            comps, pos, sz = detect(mask, min_size, _spacing(kind, d, name))
            if comps.ndim == 3:  # what the overlay shows: the first component along Z
                first = np.argmax(comps > 0, axis=0)
                comps = np.take_along_axis(comps, first[None], 0)[0]
            np.save(out / "comps" / f"{t}.npy", comps)
            points.append(pos)
            sizes.append(sz)
            shapes.append(list(mask.shape))
        obs = link(points, method, max_dist, max_gap, sigma_acc, sigma_meas)

    ids = [[0] * len(p) for p in points]  # track of each object, 0 = in a track too short
    tracks, dropped = [], 0
    for o in obs:
        if len(o) < max(1, min_length) and method != "labels":
            dropped += 1
            continue
        tid = o[0][3] if method == "labels" else len(tracks) + 1
        pts = []
        for e in o:
            t, i = e[0], e[1]
            ids[t][i] = tid
            p = {"t": t, "i": i, "x": float(points[t][i][0]), "y": float(points[t][i][1]), "size": int(sizes[t][i])}
            if points[t].shape[1] == 3:
                p["z"] = float(points[t][i][2])
            if len(e) > 2 and method == "kalman":
                p["fx"], p["fy"] = float(e[2][0]), float(e[2][1])
                if len(e[2]) == 3:
                    p["fz"] = float(e[2][2])
            pts.append(p)
        tracks.append(_track(tid, pts))
    result = {
        "source": source, "kind": kind, "name": _tk_split(sid)[1] if kind == "tk2d" else sid, "frames": frames, "shapes": shapes,
        "dims": 3 if kind[-2:] == "3d" else 2,
        "params": {"method": method, "max_dist": max_dist, "max_gap": max_gap, "min_size": min_size,
                   "min_length": min_length, "class": cls, "sigma_acc": sigma_acc, "sigma_meas": sigma_meas},
        "objects": [len(p) for p in points], "ids": ids, "tracks": tracks, "dropped": dropped,
        "seconds": round(time.time() - t0, 2), "date": time.strftime("%Y-%m-%d %H:%M"),
        "edits": 0, "saved_to": saved_to,
    }
    if result["dims"] == 2:  # every object, in a track or not: what the corrections need
        result["pos"] = [np.round(np.asarray(q, float).reshape(-1, 2), 2).tolist() for q in points]
        result["sizes"] = [[int(v) for v in z] for z in sizes]
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def result(source: str) -> dict:
    kind, sid = _parse(source)
    p = _result_dir(kind, sid) / "result.json"
    if not p.exists():
        raise FileNotFoundError(source)
    return json.loads(p.read_text(encoding="utf-8"))


def overlay(source: str, t: int) -> bytes:
    """RGBA PNG of the objects of frame t, each one the color of its track
    (gray when in a track shorter than the minimum length)."""
    res = result(source)
    kind, sid = _parse(source)
    if not 0 <= t < len(res["frames"]):
        raise FileNotFoundError(t)
    comps = np.load(_result_dir(kind, sid) / "comps" / f"{t}.npy")
    lut = np.zeros((len(res["ids"][t]) + 1, 4), np.uint8)
    for i, tid in enumerate(res["ids"][t], 1):
        lut[i] = (*color(tid), 255) if tid else (128, 128, 128, 160)
    buf = io.BytesIO()
    Image.fromarray(lut[comps], "RGBA").save(buf, "PNG")
    return buf.getvalue()


def trace_image(source: str) -> Image.Image:
    """RGBA picture of all the frames at once: each object the color of its
    track (later frames over earlier ones), the tracks as lines."""
    from PIL import ImageDraw
    res = result(source)
    kind, sid = _parse(source)
    h, w = res["shapes"][0][-2:]
    rgba = np.zeros((h, w, 4), np.uint8)
    for t in range(len(res["frames"])):
        comps = np.load(_result_dir(kind, sid) / "comps" / f"{t}.npy")
        lut = np.zeros((len(res["ids"][t]) + 1, 4), np.uint8)
        for i, tid in enumerate(res["ids"][t], 1):
            lut[i] = (*color(tid), 255) if tid else (128, 128, 128, 200)
        layer = lut[comps]
        on = layer[..., 3] > 0
        rgba[on] = layer[on]
    img = Image.fromarray(rgba, "RGBA")
    draw = ImageDraw.Draw(img)
    for tr in res["tracks"]:
        pts = [(p["x"] + 0.5, p["y"] + 0.5) for p in tr["points"]]
        draw.line(pts, fill=(*color(tr["id"]), 255), width=max(2, w // 200), joint="curve")
        x, y = pts[-1]
        r = max(3, w // 120)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(*color(tr["id"]), 255))
    return img


def frame_image(source: str, t: int) -> bytes:
    """The image of frame t as PNG (3D: maximum intensity projection along Z)."""
    kind, sid = _parse(source)
    d = _source_dir(kind, sid)
    frames = _frames(kind, d, sid)
    if not 0 <= t < len(frames):
        raise FileNotFoundError(t)
    if kind == "tk2d":  # the channel of date t, at the size of the prediction
        chans = np.load(d / "imgs" / f"{_tk_split(sid)[1]}.npy", mmap_mode="r")
        buf = io.BytesIO()
        Image.fromarray(storage.resize_channels(np.asarray(chans[t:t + 1]))[0]).save(buf, "PNG")
        return buf.getvalue()
    if kind == "ch2d":  # the channel of date t
        chans = np.load(d / "imgs" / f"{_tk_split(sid)[1]}.npy", mmap_mode="r")
        buf = io.BytesIO()
        Image.fromarray(np.asarray(chans[t])).save(buf, "PNG")
        return buf.getvalue()
    if kind in ("inf2d", "ds2d"):
        return (d / "imgs" / f"{frames[t]}.png").read_bytes()
    buf = io.BytesIO()
    Image.fromarray(volumes.display_volume(d, frames[t]).max(axis=0)).save(buf, "PNG")
    return buf.getvalue()


def to_csv(source: str) -> bytes:
    res = result(source)
    three = res["dims"] == 3
    kalman = res["params"]["method"] == "kalman" and not res.get("edits")
    head = ["track", "frame", "name", "x", "y"] + (["z"] if three else []) + ["size"]
    if kalman:
        head += ["kalman_x", "kalman_y"] + (["kalman_z"] if three else [])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    for tr in res["tracks"]:
        for p in tr["points"]:
            row = [tr["id"], p["t"], res["frames"][p["t"]], round(p["x"], 2), round(p["y"], 2)]
            if three:
                row.append(round(p["z"], 2))
            row.append(p["size"])
            if kalman:
                row += [round(p["fx"], 2), round(p["fy"], 2)] + ([round(p["fz"], 2)] if three else [])
            w.writerow(row)
    return buf.getvalue().encode("utf-8")


# ---------------- correction ----------------

def _objects(res: dict, kind: str, sid: str):
    """Positions and sizes of every object of every frame (results made
    before these were kept: from the components)."""
    if "pos" not in res:
        res["pos"], res["sizes"] = [], []
        for t in range(len(res["frames"])):
            comps = np.load(_result_dir(kind, sid) / "comps" / f"{t}.npy")
            n = len(res["ids"][t])
            idx = np.arange(1, n + 1)
            com = np.array(ndimage.center_of_mass(np.ones(comps.shape), comps, idx), float).reshape(-1, 2) if n else np.zeros((0, 2))
            res["pos"].append(np.round(com[:, ::-1], 2).tolist())
            res["sizes"].append(np.bincount(comps.ravel(), minlength=n + 1)[1:n + 1].astype(int).tolist())
    return res["pos"], res["sizes"]


def _rebuild(res: dict):
    """The tracks from ids[t][i] (after an edit)."""
    by_id = {}
    for t, row in enumerate(res["ids"]):
        for i, tid in enumerate(row):
            if tid:
                x, y = res["pos"][t][i]
                by_id.setdefault(tid, []).append({"t": t, "i": i, "x": float(x), "y": float(y), "size": int(res["sizes"][t][i])})
    res["tracks"] = [_track(tid, by_id[tid]) for tid in sorted(by_id)]


def pick(source: str, t: int, x: float, y: float) -> dict:
    """The object under (x, y) at frame t (pixels of the frame), or the nearest
    one within 12 px: its index, its track (0: none), its position."""
    res = result(source)
    kind, sid = _parse(source)
    if res["dims"] != 2:
        raise ValueError("Corrections are for 2D sources")
    if not 0 <= t < len(res["frames"]):
        raise FileNotFoundError(t)
    pos, _ = _objects(res, kind, sid)
    comps = np.load(_result_dir(kind, sid) / "comps" / f"{t}.npy")
    xi, yi = int(x), int(y)
    i = int(comps[yi, xi]) - 1 if 0 <= yi < comps.shape[0] and 0 <= xi < comps.shape[1] else -1
    if i < 0 and pos[t]:
        d = np.hypot(*(np.asarray(pos[t]) + 0.5 - (x, y)).T)
        i = int(np.argmin(d)) if d.min() < 12 else -1
    if i < 0:
        return {"t": t, "i": -1}
    return {"t": t, "i": i, "track": int(res["ids"][t][i]), "x": pos[t][i][0], "y": pos[t][i][1]}


def edit(source: str, op: str, t: int = 0, i: int = 0, t2: int = 0, i2: int = 0) -> dict:
    """One correction of the tracks; A = object i of frame t, B = object i2
    of frame t2.

    - swap: the tracks of A and B (same frame) exchange their objects from
      this frame on (two objects that crossed and were swapped);
    - join: A and B in one track: the track of B goes into the track of A (they
      may not share a frame); an object in no track joins the other's track,
      taking the place of its object of that frame if it has one;
    - cut: the track of A ends before A; A and what follows is a new track;
    - untrack: A is in no track (noise, a wrong object);
    - delete: the track of A is removed (its objects in no track)."""
    res = result(source)
    kind, sid = _parse(source)
    if res["dims"] != 2:
        raise ValueError("Corrections are for 2D sources")
    ids = res["ids"]
    T = len(ids)

    def obj(t, i):
        if not (0 <= t < T and 0 <= i < len(ids[t])):
            raise ValueError("No such object")
        return ids[t][i]

    _objects(res, kind, sid)
    before = [row[:] for row in ids]
    new_id = max((v for row in ids for v in row), default=0) + 1
    a = obj(t, i)
    if op == "swap":
        b = obj(t2, i2)
        if t2 != t:
            raise ValueError("Swap: pick two objects of the same frame")
        if not a or not b or a == b:
            raise ValueError("Swap: pick two objects of two different tracks")
        for u in range(t, T):
            ids[u] = [b if v == a else a if v == b else v for v in ids[u]]
    elif op == "join":
        b = obj(t2, i2)
        if a and a == b:
            raise ValueError("They are in the same track already")
        if not a and not b:
            if t == t2:
                raise ValueError("Join: two objects of the same frame cannot be in one track")
            ids[t][i] = ids[t2][i2] = new_id
        elif not a or not b:  # an object in no track joins the other's track
            tid, (u, k) = (b, (t, i)) if not a else (a, (t2, i2))
            ids[u] = [0 if v == tid else v for v in ids[u]]
            ids[u][k] = tid
        else:
            both = [u for u in range(T) if a in ids[u] and b in ids[u]]
            if both:
                raise ValueError(f"Tracks {a} and {b} are both at frame {both[0]}: cut one of them first")
            for u in range(T):
                ids[u] = [a if v == b else v for v in ids[u]]
    elif op == "cut":
        if not a:
            raise ValueError("This object is in no track")
        if not any(a in ids[u] for u in range(t)):
            raise ValueError("Nothing to cut: the track starts here")
        for u in range(t, T):
            ids[u] = [new_id if v == a else v for v in ids[u]]
    elif op == "untrack":
        if not a:
            raise ValueError("This object is in no track")
        ids[t][i] = 0
    elif op == "delete":
        if not a:
            raise ValueError("This object is in no track")
        for u in range(T):
            ids[u] = [0 if v == a else v for v in ids[u]]
    else:
        raise ValueError(f"Unknown edit {op!r}")
    hist_p = _result_dir(kind, sid) / "history.json"
    hist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.exists() else []
    hist_p.write_text(json.dumps((hist + [before])[-HISTORY:]), encoding="utf-8")
    res["edits"] = res.get("edits", 0) + 1
    return _save_result(res, kind, sid)


def undo(source: str) -> dict:
    res = result(source)
    kind, sid = _parse(source)
    hist_p = _result_dir(kind, sid) / "history.json"
    hist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.exists() else []
    if not hist:
        raise ValueError("Nothing to undo")
    _objects(res, kind, sid)
    res["ids"] = hist.pop()
    hist_p.write_text(json.dumps(hist), encoding="utf-8")
    res["edits"] = max(0, res.get("edits", 0) - 1)
    return _save_result(res, kind, sid)


def _save_result(res: dict, kind: str, sid: str) -> dict:
    _rebuild(res)
    hist_p = _result_dir(kind, sid) / "history.json"
    res["undo"] = len(json.loads(hist_p.read_text(encoding="utf-8"))) if hist_p.exists() else 0
    (_result_dir(kind, sid) / "result.json").write_text(json.dumps(res), encoding="utf-8")
    return res


def save_labels(source: str, dataset: str | None = None) -> dict:
    """The tracks as track labels of a dataset image, (T, 512, 512) uint16,
    the tracks numbered 1, 2... (objects in no track left out).

    An image of a dataset (ch2d) gets its labels; an image predicted by a
    U-Net tracking model (tk2d) is added to the dataset given (created if
    needed), with its channels, then gets them. Saving again goes to the same
    place."""
    res = result(source)
    kind, sid = _parse(source)
    if kind not in ("ch2d", "tk2d"):
        raise ValueError("Track labels are for images of several dates (a dataset image, or one predicted by a U-Net tracking model)")
    d = _source_dir(kind, sid)
    item = _tk_split(sid)[1]
    order = {tr["id"]: k for k, tr in enumerate(res["tracks"], 1)}
    labs = []
    for t, row in enumerate(res["ids"]):
        comps = np.load(_result_dir(kind, sid) / "comps" / f"{t}.npy")
        lut = np.zeros(len(row) + 1, np.uint16)
        lut[1:] = [order.get(v, 0) for v in row]
        labs.append(lut[comps])
    lab = storage.resize_labels(np.stack(labs))
    if kind == "ch2d":
        dd, target = d, item
    else:
        prev = res.get("saved_to") or {}
        dataset = storage.check_name((dataset or prev.get("dataset") or "").strip())
        dd = storage.dataset_dir(dataset)
        chans = storage.resize_channels(np.load(d / "imgs" / f"{item}.npy"))
        have = storage.channels_of(dd) if dd.exists() else None
        if have is not None and have != chans.shape[0]:
            raise ValueError(f"The images of {dataset!r} have {have} channel(s), this one {chans.shape[0]}")
        target = prev["item"] if prev.get("dataset") == dataset else item
        if prev.get("dataset") != dataset:
            base, n = target, 1
            while (dd / "imgs" / f"{target}.png").exists():
                n += 1
                target = f"{base}_{n}"
        (dd / "imgs").mkdir(parents=True, exist_ok=True)
        np.save(dd / "imgs" / f"{target}.npy", chans)
        storage.composite(chans).save(dd / "imgs" / f"{target}.png")
    (dd / "masks").mkdir(parents=True, exist_ok=True)
    np.save(storage.labels_path(dd, target), lab)
    png = dd / "masks" / f"{target}.png"
    if not png.exists() or not np.asarray(Image.open(png)).any():  # the objects of all the dates
        Image.fromarray((lab.max(0) > 0).astype(np.uint8) * 255).save(png)
    res["saved_to"] = {"dataset": dd.name, "item": target}
    (_result_dir(kind, sid) / "result.json").write_text(json.dumps(res), encoding="utf-8")
    return {"dataset": dd.name, "item": target, "tracks": len(order), "frames": len(labs)}
