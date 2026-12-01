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
  algorithm.

Distances are in pixels (Z in X pixels, from the spacing). A track may miss up
to max_gap frames; an object linked to no track starts a new one.

Sources are inference sessions (2D and 3D) and datasets (their masks). The
result of a source is kept in data/processing/tracking/<kind>_<id>/:
result.json, and for each frame the components (uint16, projected along Z in
3D) that the overlay colors by track.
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
}
METHODS = ("nearest", "hungarian", "kalman")


# ---------------- sources ----------------

def _source_dir(kind: str, sid: str) -> Path:
    if kind == "inf2d":
        from .inference import session_dir
        return session_dir(sid)
    if kind == "inf3d":
        return nnunet_backend.session_dir(sid)
    d =storage.dataset_dir(sid) if kind == "ds2d" else volumes.dataset_dir(sid)
    if not d.exists():
        raise FileNotFoundError(sid)
    return d


def _frames(kind: str, d: Path) -> list[str]:
    """Names of the frames that have a mask, in natural name order."""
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
    if kind in ("inf2d", "ds2d"):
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


# ---------------- running on a source ----------------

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
    if max_dist <= 0:
        raise ValueError("The maximum distance must be positive")
    d = _source_dir(kind, sid)
    frames = _frames(kind, d)
    if len(frames) < 2:
        raise ValueError("Tracking needs at least two frames with a mask")
    out = _result_dir(kind, sid)
    shutil.rmtree(out, ignore_errors=True)
    (out / "comps").mkdir(parents=True)
    t0 = time.time()
    points, sizes, shapes = [], [], []
    for t, name in enumerate(frames):
        mask = _load_mask(kind, d, name, cls)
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
        if len(o) < max(1, min_length):
            dropped += 1
            continue
        tid = len(tracks) + 1
        pts = []
        for e in o:
            t, i = e[0], e[1]
            ids[t][i] = tid
            p = {"t": t, "x": float(points[t][i][0]), "y": float(points[t][i][1]), "size": int(sizes[t][i])}
            if points[t].shape[1] == 3:
                p["z"] = float(points[t][i][2])
            if len(e) > 2:
                p["fx"], p["fy"] = float(e[2][0]), float(e[2][1])
                if len(e[2]) == 3:
                    p["fz"] = float(e[2][2])
            pts.append(p)
        xyz = np.array([[p["x"], p["y"], p.get("z", 0.0)] for p in pts])
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        dur = pts[-1]["t"] - pts[0]["t"]
        tracks.append({"id": tid, "start": pts[0]["t"], "end": pts[-1]["t"], "n": len(pts),
                       "path": float(steps.sum()), "net": float(np.linalg.norm(xyz[-1] - xyz[0])),
                       "speed": float(steps.sum() / dur) if dur else 0.0,
                       "color": "#%02x%02x%02x" % color(tid), "points": pts})
    result = {
        "source": source, "kind": kind, "name": sid, "frames": frames, "shapes": shapes,
        "dims": 3 if kind[-2:] == "3d" else 2,
        "params": {"method": method, "max_dist": max_dist, "max_gap": max_gap, "min_size": min_size,
                   "min_length": min_length, "class": cls, "sigma_acc": sigma_acc, "sigma_meas": sigma_meas},
        "objects": [len(p) for p in points], "ids": ids, "tracks": tracks, "dropped": dropped,
        "seconds": round(time.time() - t0, 2), "date": time.strftime("%Y-%m-%d %H:%M"),
    }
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


def frame_image(source: str, t: int) -> bytes:
    """The image of frame t as PNG (3D: maximum intensity projection along Z)."""
    kind, sid = _parse(source)
    d = _source_dir(kind, sid)
    frames = _frames(kind, d)
    if not 0 <= t < len(frames):
        raise FileNotFoundError(t)
    if kind in ("inf2d", "ds2d"):
        return (d / "imgs" / f"{frames[t]}.png").read_bytes()
    buf = io.BytesIO()
    Image.fromarray(volumes.display_volume(d, frames[t]).max(axis=0)).save(buf, "PNG")
    return buf.getvalue()


def to_csv(source: str) -> bytes:
    res = result(source)
    three = res["dims"] == 3
    kalman = res["params"]["method"] == "kalman"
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
