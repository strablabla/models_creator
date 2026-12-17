"""Training in a background thread, with metrics the page polls.

The data handling, the metrics and the status are shared; the model and the
training steps come from PyTorch (here) or TensorFlow (tf_backend.py),
whichever the settings name.

Two tasks for 2D datasets:
- segmentation: one mask per image (the classic U-Net). One class: one output,
  sigmoid; N >= 2 classes (classes.json of the dataset): N + 1 outputs
  (background first), softmax, one class per pixel; or, with overlapping
  classes (cfg["overlap"]), N outputs, a sigmoid each: every class is a
  yes / no of its own, so a pixel may have several; with groups of
  interchangeable classes (cfg["groups"], PyTorch), each object takes the
  class of its group the network gives it (instances.recolor), so that the
  objects come out separated in the classes;
- tracking (PyTorch only), for images whose channels are dates: the network
  looks at a window of 3 dates (t - 1, t, t + 1) and gives where the objects
  are at t, and on their pixels their displacement (dx, dy) from t to t + 1.
  The same network runs on every date, so each image of T dates gives T
  examples, and a model works for any number of dates. The targets come from
  the track labels of the dataset (masks/<item>.npy). Linking the objects
  with those displacements is done by tracking.link_unet.
"""
import random
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import instances, settings, storage
from .unet import UNet, count_parameters

TORCH_DEFAULT_THREADS = torch.get_num_threads()


def apply_torch_threads():
    n = settings.get()["threads"]
    torch.set_num_threads(n or TORCH_DEFAULT_THREADS)


def pick_device():
    """PyTorch device: the GPU when one is usable and the settings allow it."""
    if settings.get()["device"] != "cpu" and torch.cuda.is_available():
        try:
            torch.zeros(1).cuda()
            return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def load_pair(ds_dir: Path, item: str):
    """(H, W, N) uint8 image (N = 3 for RGB, else its channels) and its
    classes, (H, W) uint8 0..C (one class: 0 / 1)."""
    return storage.image_array(ds_dir, item), storage.load_mask(ds_dir, item)


def augment(img, mask):
    k = random.randint(0, 3)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        # brightness / contrast jitter (the same for every channel)
        a = random.uniform(0.8, 1.2)
        b = random.uniform(-20, 20)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


DISP_SCALE = 16.0  # displacements are learnt in units of 16 px
POS_WEIGHT = 10.0  # the objects of one date are few pixels: their errors count more


def window(img: np.ndarray, t: int) -> np.ndarray:
    """(H, W, T) image of T dates -> (H, W, 3): dates t - 1, t, t + 1 (the
    first and last dates repeated at the ends)."""
    T = img.shape[2]
    return np.ascontiguousarray(img[:, :, [max(t - 1, 0), t, min(t + 1, T - 1)]])


def tracking_sample(img, lab, t):
    """Window of date t and the labels of t and t + 1 (none after the last)."""
    nxt = lab[t + 1] if t + 1 < lab.shape[0] else np.zeros_like(lab[t])
    return window(img, t), np.stack([lab[t], nxt])


def load_tracks(ds_dir: Path, item: str):
    """(H, W, N) uint8 image and (T, H, W) uint16 track labels."""
    return storage.image_array(ds_dir, item), np.load(storage.labels_path(ds_dir, item))


def augment_tracks(img, lab):
    k = random.randint(0, 3)
    img, lab = np.rot90(img, k, axes=(0, 1)), np.rot90(lab, k, axes=(1, 2))
    if random.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, :, ::-1]
    if random.random() < 0.5:
        a = random.uniform(0.8, 1.2)
        b = random.uniform(-20, 20)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def track_targets(lab: np.ndarray):
    """(T, H, W) labels -> presence (T, H, W), displacement (T-1, 2, H, W) in
    DISP_SCALE units and its weight (T-1, H, W): on the pixels of an object at
    t, the move of its centroid from t to t + 1 (when it is there at t + 1).
    Computed after the augmentation, so rotations and flips turn the vectors."""
    T, H, W = lab.shape
    presence = (lab > 0).astype(np.float32)
    disp = np.zeros((T - 1, 2, H, W), np.float32)
    weight = np.zeros((T - 1, H, W), np.float32)
    n = int(lab.max())
    if n == 0:
        return presence, disp, weight
    yy, xx = np.mgrid[0:H, 0:W]
    cen = np.full((T, n + 1, 2), np.nan)
    for t in range(T):
        f = lab[t].ravel()
        cnt = np.bincount(f, minlength=n + 1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cen[t, :, 0] = np.bincount(f, xx.ravel(), n + 1) / cnt
            cen[t, :, 1] = np.bincount(f, yy.ravel(), n + 1) / cnt
    for t in range(T - 1):
        move = cen[t + 1] - cen[t]  # (n + 1, 2), nan when absent at t or t + 1
        ok = ~np.isnan(move).any(1)
        ok[0] = False
        move = np.where(ok[:, None], move, 0) / DISP_SCALE
        disp[t, 0], disp[t, 1] = move[lab[t], 0], move[lab[t], 1]
        weight[t] = ok[lab[t]]
    return presence, disp, weight


def tracks_to_tensors(pairs):
    """pairs of (window (H, W, 3), labels of t and t + 1 (2, H, W))."""
    x = torch.from_numpy(np.stack([p[0] for p in pairs])).permute(0, 3, 1, 2).float() / 255.0
    tg = [track_targets(p[1]) for p in pairs]
    return x, (torch.from_numpy(np.stack([t[0][:1] for t in tg])),
               torch.from_numpy(np.stack([t[1] for t in tg])), torch.from_numpy(np.stack([t[2] for t in tg])))


def tracking_loss(out, y):
    presence, disp, weight = y
    T = presence.shape[1]
    logits = out[:, :T]
    d = out[:, T:].reshape(disp.shape)
    seg = (F.binary_cross_entropy_with_logits(logits, presence, pos_weight=torch.tensor(POS_WEIGHT, device=out.device))
           + dice_loss(logits, presence))
    err = (d - disp).abs().sum(2)  # L1 of (dx, dy), per pixel
    reg = (err * weight).sum() / weight.sum().clamp(min=1)
    return seg + reg


def to_tensors(pairs, n_classes=1, overlap=False, bits=False):
    """y: (B, 1, H, W) float 0 / 1 for one class, (B, H, W) long classes else;
    overlapping classes: (B, N, H, W) float 0 / 1, one plane per class (the
    masks hold bits when `bits`, class numbers else)."""
    x = torch.from_numpy(np.stack([p[0] for p in pairs])).permute(0, 3, 1, 2).float() / 255.0
    if overlap:
        return x, torch.from_numpy(np.stack([storage.multi_hot(p[1], n_classes, bits) for p in pairs])).float()
    y = torch.from_numpy(np.stack([p[1] for p in pairs]).astype(np.int64))
    if n_classes == 1:
        return x, (y > 0).unsqueeze(1).float()
    return x, y


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def multiclass_loss(logits, target):
    """Cross-entropy + soft Dice averaged over the classes (not the
    background): a small class counts as much as a large one."""
    ce = F.cross_entropy(logits, target)
    p = torch.softmax(logits, 1)[:, 1:]
    t = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (p * t).sum(dim=(0, 2, 3))
    union = p.sum(dim=(0, 2, 3)) + t.sum(dim=(0, 2, 3))
    return ce + (1 - (2 * inter + 1) / (union + 1)).mean()


def multilabel_loss(logits, target):
    """Overlapping classes: binary cross-entropy on the logits of each class
    (BCEWithLogits) + soft Dice averaged over the classes."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(0, 2, 3))
    union = p.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    return bce + (1 - (2 * inter + 1) / (union + 1)).mean()


class Counts:
    """Pixel confusion matrix (rows: truth, columns: prediction; 0 is the
    background), summed over an epoch."""

    def __init__(self):
        self.conf = None
        self.ml = None  # overlapping classes: (N, 4) tp, fp, fn, tn of each class
        self.loss = 0.0
        self.n = 0
        self.objects = None  # interchangeable classes: objects found tp, fp, fn and their IoUs
        self.disp_err = 0.0  # tracking: summed error of the displacements (px)
        self.disp_n = 0

    def add_conf(self, conf, loss, n):
        conf = np.asarray(conf, dtype=np.int64)
        self.conf = conf if self.conf is None else self.conf + conf
        self.loss += float(loss) * n
        self.n += n

    def add_ml(self, stats, loss, n):
        stats = np.asarray(stats, dtype=np.int64)
        self.ml = stats if self.ml is None else self.ml + stats
        self.loss += float(loss) * n
        self.n += n

    def add_objects(self, tp, fp, fn, ious):
        o = self.objects or [0, 0, 0, []]
        self.objects = [o[0] + tp, o[1] + fp, o[2] + fn, o[3] + list(ious)]

    def add(self, tp, fp, tn, fn, loss, n):
        self.add_conf([[int(tn), int(fp)], [int(fn), int(tp)]], loss, n)

    def add_torch(self, logits, target, loss, threshold=0.5):
        if logits.shape[1] == 1:  # one class (or tracking presence)
            pred = torch.sigmoid(logits) > threshold
            t = target > 0.5
            self.add((pred & t).sum(), (pred & ~t).sum(), (~pred & ~t).sum(), (~pred & t).sum(),
                     loss, target.shape[0])
            return
        if target.dim() == logits.dim():  # overlapping classes: each class on its own
            pred, t = logits > 0, target > 0.5  # sigmoid > 0.5
            s = lambda v: v.sum(dim=(0, 2, 3))
            self.add_ml(torch.stack([s(pred & t), s(pred & ~t), s(~pred & t), s(~pred & ~t)], 1).cpu().numpy(),
                        loss, target.shape[0])
            return
        k = logits.shape[1]
        conf = torch.bincount((target * k + logits.argmax(1)).flatten(), minlength=k * k).reshape(k, k)
        self.add_conf(conf.cpu().numpy(), loss, target.shape[0])

    def add_tracking(self, out, y, loss, threshold=0.5):
        presence, disp, weight = y
        T = presence.shape[1]
        self.add_torch(out[:, :T], presence, loss, threshold)
        d = out[:, T:].reshape(disp.shape)
        err = torch.linalg.vector_norm(d - disp, dim=2) * DISP_SCALE
        self.disp_err += float((err * weight).sum())
        self.disp_n += int(weight.sum())

    def result(self):
        """Accuracy over all the pixels; precision, recall and IoU of the
        object, or with several classes their mean over the classes seen
        (in the truth or the prediction), and the IoU of each class."""
        if self.ml is not None:
            return self._result_ml()
        conf = self.conf if self.conf is not None else np.zeros((2, 2), np.int64)
        extra = {"disp_err": self.disp_err / self.disp_n} if self.disp_n else {}
        prec, rec, iou, per = [], [], [], []
        for c in range(1, conf.shape[0]):
            tp = int(conf[c, c])
            fp, fn = int(conf[:, c].sum()) - tp, int(conf[c, :].sum()) - tp
            if tp + fp + fn == 0:
                per.append(None)
                continue
            # no positive prediction at all: precision undefined, shown as 0
            prec.append(tp / (tp + fp) if tp + fp else 0.0)
            rec.append(tp / (tp + fn) if tp + fn else 0.0)
            iou.append(tp / (tp + fp + fn))
            per.append(iou[-1])
        mean = lambda v: float(np.mean(v)) if v else 0.0
        if conf.shape[0] > 2:
            extra["class_iou"] = per
        return extra | {
            "loss": self.loss / max(self.n, 1),
            "accuracy": int(np.trace(conf)) / max(int(conf.sum()), 1),
            "precision": mean(prec), "recall": mean(rec), "iou": mean(iou),
        }


    def _result_ml(self):
        """Overlapping classes: each class is a yes / no of its own; the
        means are over the classes seen, accuracy over the classes."""
        prec, rec, iou, per, acc = [], [], [], [], []
        for tp, fp, fn, tn in self.ml.tolist():
            acc.append((tp + tn) / max(tp + fp + fn + tn, 1))
            if tp + fp + fn == 0:
                per.append(None)
                continue
            prec.append(tp / (tp + fp) if tp + fp else 0.0)
            rec.append(tp / (tp + fn) if tp + fn else 0.0)
            iou.append(tp / (tp + fp + fn))
            per.append(iou[-1])
        mean = lambda v: float(np.mean(v)) if v else 0.0
        out = {"class_iou": per, "loss": self.loss / max(self.n, 1), "accuracy": mean(acc),
               "precision": mean(prec), "recall": mean(rec), "iou": mean(iou)}
        if self.objects:
            tp, fp, fn, ious = self.objects
            out.update(objects=tp + fn, objects_found=tp, objects_f1=2 * tp / max(2 * tp + fp + fn, 1),
                       objects_iou=mean(ious))
        return out


END_STATES = ("done", "stopped", "error")


def copy_model(name: str) -> str:
    """Copies the model (file, or nnU-Net folder) and its .json to the folder of
    Settings > Models, if one is set. Returns the end of the message to show."""
    folder = settings.get().get("copy_dir")
    if not folder:
        return ""
    try:
        dest = Path(folder)
        if not dest.is_dir():
            raise FileNotFoundError(f"no folder {dest}")
        src = storage.model_path(name)
        if src.is_dir():
            shutil.copytree(src, dest / src.name, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest / src.name)
        meta = storage.model_meta_path(name)
        if meta.exists() and meta != src:
            shutil.copy2(meta, dest / meta.name)
        return f" · copied to {dest / src.name}"
    except Exception as e:
        return f" · not copied ({e})"


class Trainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_flag = threading.Event()
        self.status = {"state": "idle", "message": "", "history": [], "config": None}
        self.on_stop = None  # set by a training that must end a process (nnU-Net)
        # the end state (done, stopped, error) given during a training is held
        # back until its thread has finished (the model saved with its whole
        # history): until then the page sees it running and another cannot start
        self._hold = False
        self._final = None

    def snapshot(self):
        with self.lock:
            s = dict(self.status)
            s["history"] = list(self.status.get("history", []))
            s["log"] = list(self.status.get("log", []))[-80:]
            return s

    def set(self, **kw):
        with self.lock:
            if self._hold and kw.get("state") in END_STATES:
                kw = dict(kw)
                self._final = kw.pop("state")
            self.status.update(kw)

    def start(self, cfg: dict):
        if self.thread and self.thread.is_alive():
            if self.status.get("state") in END_STATES:  # its very last steps
                self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("A training is already running")
        storage.check_name(cfg["dataset"])
        storage.check_name(cfg["model_name"])
        cfg = dict(cfg, framework=cfg.get("framework") or settings.get()["framework"])
        if cfg.get("init_model"):
            cfg["framework"] = init_framework(cfg)
        if cfg["framework"] == "tensorflow" and not tensorflow_installed():
            raise ValueError("TensorFlow is not installed")
        if cfg["framework"] == "nnunet":
            from . import nnunet_backend, volumes
            if not nnunet_backend.installed():
                raise ValueError("nnU-Net is not installed (run install.cmd again)")
            if not volumes.dataset_dir(cfg["dataset"]).exists():
                raise ValueError(f"No 3D dataset named {cfg['dataset']!r}")
            if cfg.get("configuration") not in nnunet_backend.CONFIGURATIONS:
                raise ValueError(f"configuration must be one of {', '.join(nnunet_backend.CONFIGURATIONS)}")
        # continuing a 2D model (starting from it, under its own name): its
        # epochs, curves, best epoch and time go on; it is replaced only by a
        # better epoch (validation loss)
        prev = {}
        cfg["continue"] = bool(cfg.get("init_model") and cfg["init_model"] == cfg["model_name"]
                               and cfg["framework"] != "nnunet")
        if cfg["continue"]:
            prev = previous_meta(cfg["model_name"])
            # the model it was started from at first, if any (the card says so)
            tc = prev.get("train_config") or {}
            first = tc.get("started_from") if tc.get("continue") else tc.get("init_model")
            cfg["started_from"] = first if first != cfg["model_name"] else None
        history = list(prev.get("history") or [])
        epoch0 = history[-1]["epoch"] if history else 0
        self.stop_flag.clear()
        self.status = {
            "state": "starting",
            "message": {"tensorflow": "Loading TensorFlow…", "nnunet": "Preparing the nnU-Net dataset…"}.get(
                cfg["framework"], "Preparing…"),
            "history": history, "config": cfg,
            "epoch": epoch0, "epochs": epoch0 + cfg["epochs"], "epoch0": epoch0, "batch": 0, "batches": 0,
            "batch_loss": None, "started": time.time(), "ended": None, "best": prev.get("best") if history else None,
            "prev_seconds": storage.training_seconds(prev) or 0.0,
        }
        self._hold, self._final = True, None
        self.thread = threading.Thread(target=self._run, args=(cfg,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        if self.on_stop:
            self.on_stop()

    @property
    def stopping(self):
        return self.stop_flag.is_set()

    def elapsed(self) -> float:
        """Training time so far, with that of the training continued."""
        s = self.status
        return s.get("prev_seconds", 0) + (s.get("ended") or time.time()) - s["started"]

    def _run(self, cfg):
        try:
            self._finish(cfg)
        finally:
            with self.lock:
                self._hold = False
                self.status["state"] = self._final or self.status["state"]

    def _finish(self, cfg):
        try:
            self._train(cfg)
        except Exception as e:  # shown in the page
            self.set(state="error", message=f"Error: {e}")
        self.set(ended=time.time())
        best = self.status.get("best")
        if self._final in ("done", "stopped") and best:
            total = self.elapsed()
            if cfg["framework"] != "nnunet":
                try:
                    finish_meta(cfg, list(self.status["history"]), total)
                except Exception:
                    pass
            reached = f", reached after {fmt_duration(best['elapsed'])}" if best.get("elapsed") is not None else ""
            self.set(message=f"{self.status['message']} · {fmt_duration(total)} of training"
                             f"{' in all' if self.status.get('prev_seconds') else ''} (best model at epoch {best['epoch']}{reached})"
                             f"{copy_model(cfg['model_name'])}")

    def _train(self, cfg):
        if cfg["framework"] == "nnunet":
            from .nnunet_backend import train
            return train(self, cfg)
        ds_dir = storage.dataset_dir(cfg["dataset"])
        items = storage.list_items(cfg["dataset"])
        tracking = cfg.get("task") == "tracking"
        if tracking:
            if cfg["framework"] != "pytorch":
                raise RuntimeError("The U-Net tracking trains with PyTorch only (Settings)")
            items = [i for i in items if storage.labels_path(ds_dir, i["name"]).exists()]
            if not items:
                raise RuntimeError("No image of this dataset has track labels (a TIFF mask of one page per date)")
        else:
            if cfg.get("only_annotated", True):
                items = [i for i in items if i["annotated"]]
            if cfg.get("skip_to_review", True):
                unchecked = [i for i in items if i["to_review"]]
                items = [i for i in items if not i["to_review"]]
                if unchecked and not items:
                    raise RuntimeError(f"The {len(unchecked)} annotated image(s) of this dataset are predictions "
                                       "still to verify: verify them in Annotation, or uncheck "
                                       "\"Leave out the masks still to verify\"")
        names = [i["name"] for i in items]
        if not names:
            raise RuntimeError("No annotated image in this dataset")
        rng = random.Random(cfg.get("seed", 0))
        rng.shuffle(names)
        n_val = int(round(len(names) * cfg["val_split"]))
        if len(names) >= 2:
            n_val = min(max(n_val, 1), len(names) - 1)
            val, train = names[:n_val], names[n_val:]
        else:
            val, train = names, names
        cfg["in_channels"] = storage.channels_of(ds_dir) or 3
        if not tracking:
            cfg["classes"] = storage.read_classes(ds_dir)
            # overlapping classes: asked, or the masks of the dataset overlap
            cfg["mask_bits"] = storage.read_overlap(ds_dir)
            cfg["overlap"] = len(cfg["classes"]) > 1 and (cfg["mask_bits"] or bool(cfg.get("overlap")))
            if cfg.get("groups"):
                if not cfg["overlap"]:
                    raise RuntimeError("Interchangeable classes need overlapping classes (a sigmoid per class)")
                if cfg["framework"] != "pytorch":
                    raise RuntimeError("Interchangeable classes train with PyTorch only (Settings)")
                instances.parse_groups(cfg["groups"], len(cfg["classes"]))
            else:
                cfg["groups"] = None
        if tracking:
            cfg["frames"] = int(np.load(storage.labels_path(ds_dir, names[0]), mmap_mode="r").shape[0])
            if cfg["frames"] != cfg["in_channels"]:
                raise RuntimeError(f"The images have {cfg['in_channels']} channels but their track labels "
                                   f"{cfg['frames']} dates: for the U-Net tracking each channel is a date")
            # one example per (image, date)
            train = [(n, t) for n in train for t in range(cfg["frames"])]
            val = [(n, t) for n in val for t in range(cfg["frames"])]
        cache = {}

        def get(name):
            if name not in cache:
                cache[name] = (load_tracks if tracking else load_pair)(ds_dir, name)
                if cache[name][0].shape[2] != cfg["in_channels"]:
                    raise RuntimeError(f"{name} has {cache[name][0].shape[2]} channel(s), "
                                       f"the other images {cfg['in_channels']}")
                if tracking and cache[name][1].shape[0] != cfg["frames"]:
                    raise RuntimeError(f"The track labels of {name} have {cache[name][1].shape[0]} dates, "
                                       f"the others {cfg['frames']}")
            return cache[name]

        def batch(names_, aug):
            if tracking:
                pairs = [tracking_sample(*get(n), t) for n, t in names_]
                return [augment_tracks(*p) for p in pairs] if aug else pairs
            pairs = [get(n) for n in names_]
            if aug:
                pairs = [augment(*p) for p in pairs]
            return pairs

        run = _train_torch
        if cfg["framework"] == "tensorflow":
            from .tf_backend import train as run
        out_path = run(self, cfg, train, val, batch, rng)
        best = self.status.get("best")
        if best is None:
            self.set(state="stopped", message="Stopped before the end of the first epoch: no model saved")
            return
        word = "Stopped" if self.stopping else "Done"
        if cfg.get("continue") and best["epoch"] <= self.status["epoch0"]:
            self.set(state="stopped" if self.stopping else "done",
                     message=f"{word}: no epoch better than epoch {best['epoch']} (validation loss "
                             f"{best['val']['loss']:.4f}): {out_path.name} is kept as it was")
            return
        self.set(state="stopped" if self.stopping else "done",
                 message=f"{word}: best model (epoch {best['epoch']}) saved as {out_path.name}")

    def end_epoch(self, epoch, tr, va, lr, save):
        """Record an epoch; save(best_row, history) is called when it is the best so far."""
        row = {"epoch": epoch, "train": tr.result(), "val": va.result(), "lr": lr, "time": time.time(),
               "elapsed": self.elapsed()}
        with self.lock:
            self.status["history"].append(row)
            history = list(self.status["history"])
            best = self.status.get("best")
        if best is None or row["val"]["loss"] < best["val"]["loss"]:
            save(row, history)
            self.set(best=row)

    def meta(self, cfg, best, history):
        return {
            "framework": cfg["framework"], "dataset": cfg["dataset"], "epoch": best["epoch"],
            "train_config": cfg, "best": best, "history": history, "size": storage.SIZE,
            "date": datetime.now().isoformat(timespec="seconds"), "total_seconds": self.elapsed(),
            "images": self.status.get("images"),  # {train, val}: the images the training used
        }


def fmt_duration(sec: float) -> str:
    sec = int(round(sec))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s" if m else f"{s} s"


def previous_meta(name: str) -> dict:
    """The training record of a 2D model (PyTorch checkpoint or Keras JSON)."""
    import json
    path = storage.model_path(name)
    if path.suffix in (".keras", ".h5"):
        try:
            return json.loads(storage.model_meta_path(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    return (obj.get("meta") or {}) if isinstance(obj, dict) else {}


def finish_meta(cfg, history, total):
    """At the end of a training: the whole history (also the epochs after
    the best one) and the whole time, in the record of the model saved."""
    import json
    path = storage.model_path(cfg["model_name"])
    if path.suffix in (".keras", ".h5"):
        mp = storage.model_meta_path(cfg["model_name"])
        meta = json.loads(mp.read_text(encoding="utf-8"))
        meta.update(history=history, total_seconds=total)
        mp.write_text(json.dumps(meta), encoding="utf-8")
        return
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    obj.setdefault("meta", {}).update(history=history, total_seconds=total)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _train_torch(trainer, cfg, train, val, batch, rng):
    apply_torch_threads()
    device = pick_device()
    torch.manual_seed(cfg.get("seed", 0))
    tracking = cfg.get("task") == "tracking"
    T = cfg.get("frames", 0)
    nc = 1 if tracking else len(cfg.get("classes") or [0])
    # tracking: dates t - 1, t, t + 1 in; presence at t, dx, dy out
    n_in = 3 if tracking else cfg.get("in_channels", 3)
    overlap = bool(cfg.get("overlap"))
    n_out = 3 if tracking else out_channels(nc, overlap)
    if cfg.get("init_model"):
        model = init_torch_model(cfg, n_in, n_out).to(device)
    else:
        model = UNet(in_channels=n_in, out_channels=n_out, base=cfg["base"], depth=cfg["depth"]).to(device)
    to_t = tracks_to_tensors if tracking else (lambda pairs: to_tensors(pairs, nc, overlap, cfg.get("mask_bits")))

    def loss_fn(out, y):
        if tracking:
            return tracking_loss(out, y)
        if overlap:
            return multilabel_loss(out, y)
        if nc > 1:
            return multiclass_loss(out, y)
        return F.binary_cross_entropy_with_logits(out, y) + dice_loss(out, y)

    def count(c, out, y, loss):
        (c.add_tracking if tracking else c.add_torch)(out, y, loss)

    def dev(y):
        return tuple(v.to(device) for v in y) if tracking else y.to(device)

    groups = instances.parse_groups(cfg.get("groups"), nc) if not tracking else []

    def recolor(logits, y):
        """Interchangeable classes: each object of the truth takes the class
        of its group the network gives it most (neighbors apart), from its
        sigmoids: the network only has to keep one class along each object and
        differ from its neighbors, whatever the class (a rule by position, from
        the top, would make the class of an object depend on objects far away:
        long worms crossing in chains could not learn it)."""
        if not groups:
            return y
        t = y.cpu().numpy()
        p = torch.sigmoid(logits.detach()).float().cpu().numpy()
        return torch.from_numpy(np.stack([instances.recolor(t[i], p[i], groups) for i in range(len(t))])).to(y.device)

    def count_objects(c, logits, y):
        """Validation: objects found (IoU > 0.5), from the classes of the groups."""
        if not groups:
            return
        pred = (logits > 0).cpu().numpy()
        t = y.cpu().numpy() > 0.5
        for i in range(len(t)):
            po = [m for m, _, g in instances.objects(pred[i], groups) if g is not None]
            to = [m for m, _, g in instances.objects(t[i], groups, min_size=1) if g is not None]
            c.add_objects(*instances.match(po, to))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    resumed = resume_optimizer(opt, cfg) if cfg.get("continue") else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["epochs"], 1))
    bs = cfg["batch_size"]
    batches = (len(train) + bs - 1) // bs
    trainer.set(state="running", device=f"PyTorch {torch.__version__} · {device}", n_train=len(train),
                n_val=len(val), images={"train": len(train) // T if tracking else len(train),
                                        "val": len(val) // T if tracking else len(val)}, params=count_parameters(model), batches=batches,
                message=(f"{len(train) // T} training images, {len(val) // T} validation images ({T} dates each)"
                         if tracking else f"{len(train)} training images, {len(val)} validation images")
                        + (f", {cfg['in_channels']} channels" if cfg.get("in_channels", 3) != 3 and not tracking else "")
                        + (f", {nc} {'overlapping ' if overlap else ''}classes" if nc > 1 else "")
                        + (f", interchangeable {' | '.join('-'.join(str(k + 1) for k in g) for g in groups)}" if groups else "")
                        + (" · U-Net tracking, a window of 3 dates" if tracking else "")
                        + {True: " · Adam state resumed", False: " · Adam state not in the model: restarted"}
                        .get(resumed, ""))
    out_path = storage.MODELS / f"{cfg['model_name']}.pt"
    keep_opt = settings.get()["save_optimizer"]

    def save(best, history):
        ckpt = {
            "format": "models_creator.unet.v1",
            "config": dict(model.config, **({"task": "tracking", "frames": T, "window": 3, "disp_scale": DISP_SCALE}
                                            if tracking else {"classes": cfg["classes"], "overlap": overlap,
                                                             "groups": cfg.get("groups")})),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": trainer.meta(cfg, best, history),
        }
        if keep_opt:  # Adam's moments at this epoch, so that a continued training goes on from them
            ckpt["optimizer"] = _to_cpu(opt.state_dict())
        tmp = out_path.with_suffix(".tmp")
        torch.save(ckpt, tmp)
        tmp.replace(out_path)
        storage.remove_other_model_files(cfg["model_name"], keep=out_path)

    e0 = trainer.status.get("epoch0", 0)
    for epoch in range(e0 + 1, e0 + cfg["epochs"] + 1):
        model.train()
        rng.shuffle(train)
        tr = Counts()
        for b in range(batches):
            if trainer.stopping:
                break
            x, y = to_t(batch(train[b * bs:(b + 1) * bs], cfg.get("augment", True)))
            x, y = x.to(device), dev(y)
            logits = model(x)
            y = recolor(logits, y)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            count(tr, logits.detach(), y, loss.item())
            trainer.set(epoch=epoch, batch=b + 1, batch_loss=loss.item())
        if trainer.stopping:
            break
        sched.step()
        model.eval()
        va = Counts()
        with torch.no_grad():
            for b in range(0, len(val), bs):
                x, y = to_t(batch(val[b:b + bs], False))
                x, y = x.to(device), dev(y)
                logits = model(x)
                y = recolor(logits, y)
                loss = loss_fn(logits, y)
                count(va, logits, y, loss.item())
                count_objects(va, logits, y)
        trainer.end_epoch(epoch, tr, va, opt.param_groups[0]["lr"], save)
    return out_path


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    return obj


def resume_optimizer(opt, cfg):
    """A continued training: Adam takes back its moments (the running means
    of the gradients and of their squares) from the model's checkpoint, as at
    its best epoch, so its first steps are as calibrated as its last ones;
    the learning rate stays the one asked (the checkpoint's is the end of
    its cosine schedule, about 0). True when resumed, False when the model
    holds no optimizer state (saved before) or one that does not fit."""
    try:
        obj = torch.load(str(storage.model_path(cfg["init_model"])), map_location="cpu", weights_only=True)
        state = obj.get("optimizer") if isinstance(obj, dict) else None
        if not state:
            return False
        opt.load_state_dict(state)
    except (OSError, ValueError, KeyError, RuntimeError):
        return False
    for g in opt.param_groups:
        g["lr"] = cfg["lr"]
        g.pop("initial_lr", None)   # the scheduler sets it again, from lr
    return True


# ---------------- starting from an existing model ----------------

def init_framework(cfg) -> str:
    """The framework of the model a training starts from (its weights are
    taken as they are, so the new model is of the same framework), after
    checking that it suits the dataset."""
    name = cfg["init_model"]
    try:
        path = storage.model_path(name)
    except FileNotFoundError:
        raise ValueError(f"No model named {name!r}")
    if path.suffix == storage.NNUNET:
        if cfg.get("framework") != "nnunet":
            raise ValueError(f"{name} is an nnU-Net model (3D): it can only start a training on a 3D dataset")
        return "nnunet"
    if cfg.get("framework") == "nnunet":
        raise ValueError(f"{name} is a 2D U-Net: a 3D dataset can only start from an nnU-Net model")
    fw = "tensorflow" if path.suffix in (".keras", ".h5") else "pytorch"
    if fw == "tensorflow" and cfg.get("task") == "tracking":
        raise ValueError("The U-Net tracking trains with PyTorch only: choose a PyTorch model to start from")
    return fw


def out_channels(nc: int, overlap: bool) -> int:
    """Outputs of a segmentation U-Net: one class 1, N classes N + 1 (softmax),
    N overlapping classes N (a sigmoid each)."""
    return nc if overlap else 1 if nc == 1 else nc + 1


def outputs_text(n_out: int, overlap: bool) -> str:
    return f"{n_out} overlapping classes" if overlap and n_out > 1 else \
        "one class" if n_out == 1 else f"{n_out - 1} classes"


def init_torch_model(cfg, n_in: int, n_out: int):
    """The U-Net of the model cfg["init_model"], with its weights; its size
    (base filters, depth) replaces the one of the form."""
    from .inference import _unet_from_state_dict
    path = storage.model_path(cfg["init_model"])
    if zipfile.is_zipfile(path) and any(n.endswith("constants.pkl") for n in zipfile.ZipFile(path).namelist()):
        raise RuntimeError(f"{cfg['init_model']} is a TorchScript model: a training can only start from a U-Net")
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise RuntimeError(f"{cfg['init_model']} is not a U-Net model")
    tracking = cfg.get("task") == "tracking"
    if ((obj.get("config") or {}).get("task") == "tracking") != tracking:
        raise RuntimeError(f"{cfg['init_model']} is " + ("not " if tracking else "") + "a U-Net tracking model, "
                           "unlike the training asked")
    try:
        model = _unet_from_state_dict(obj.get("state_dict", obj))
    except (KeyError, RuntimeError) as e:
        raise RuntimeError(f"{cfg['init_model']} is not a U-Net of this application ({e})")
    c = model.config
    was = bool((obj.get("config") or {}).get("overlap"))
    if not tracking and c["in_channels"] == n_in and (c["out_channels"] != n_out or was != bool(cfg.get("overlap"))):
        raise RuntimeError(f"{cfg['init_model']} gives {outputs_text(c['out_channels'], was)}, this training "
                           f"{outputs_text(n_out, bool(cfg.get('overlap')))}")
    if c["in_channels"] != n_in or c["out_channels"] != n_out:
        outs = lambda n: "one class" if n == 1 else f"{n - 1} classes"
        raise RuntimeError(f"{cfg['init_model']} takes {c['in_channels']} channel(s), the images of this dataset "
                           f"have {n_in}" if c["in_channels"] != n_in else
                           f"{cfg['init_model']} gives {c['out_channels']} output(s), this training {n_out}" if tracking
                           else f"{cfg['init_model']} gives {outs(c['out_channels'])}, the dataset has {outs(n_out)}")
    cfg["base"], cfg["depth"] = c["base"], c["depth"]
    return model


def tensorflow_installed():
    from importlib.util import find_spec
    return find_spec("tensorflow") is not None


trainer = Trainer()
