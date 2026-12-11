"""TensorFlow / Keras side: the same U-Net, training loop and prediction as
the PyTorch side. Imported only when TensorFlow is used, since importing it
takes several seconds and a few hundred MB."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # no oneDNN / CPU feature notices

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import settings, storage


def _configure():
    """Threads and visible devices can only be set before TensorFlow starts
    its runtime, so they follow the settings as they were at first use."""
    s = settings.get()
    try:
        if s["threads"]:
            tf.config.threading.set_intra_op_parallelism_threads(s["threads"])
            tf.config.threading.set_inter_op_parallelism_threads(min(s["threads"], 4))
        if s["device"] == "cpu":
            tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass


_configure()


def gpus():
    return [d.name for d in tf.config.list_physical_devices("GPU")]


def info():
    return {
        "version": tf.__version__,
        "keras": keras.__version__,
        "built_with_cuda": tf.test.is_built_with_cuda(),
        "gpus": gpus(),
        "device_used": "GPU" if gpus() else "CPU",
    }


def _double_conv(x, ch):
    for _ in range(2):
        x = layers.Conv2D(ch, 3, padding="same", use_bias=False)(x)
        # momentum 0.9 = PyTorch's default; Keras' 0.99 leaves the running statistics
        # far from the data after a short training, and validation then fails
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    return x


def build_unet(base=16, depth=4, in_channels=3, out_channels=1):
    inp = keras.Input((None, None, in_channels))
    x, skips = inp, []
    for i in range(depth + 1):
        x = _double_conv(x, base * 2 ** i)
        if i < depth:
            skips.append(x)
            x = layers.MaxPooling2D(2)(x)
    for i in reversed(range(depth)):
        x = layers.Conv2DTranspose(base * 2 ** i, 2, strides=2)(x)
        x = layers.Concatenate()([skips[i], x])
        x = _double_conv(x, base * 2 ** i)
    out = layers.Conv2D(out_channels, 1)(x)  # logits, like the PyTorch U-Net
    return keras.Model(inp, out, name="unet")


def _loss(logits, y):
    bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
    p = tf.sigmoid(logits)
    inter = tf.reduce_sum(p * y, axis=[1, 2, 3])
    union = tf.reduce_sum(p, axis=[1, 2, 3]) + tf.reduce_sum(y, axis=[1, 2, 3])
    dice = tf.reduce_mean(1 - (2 * inter + 1) / (union + 1))
    return bce + dice


def _loss_multi(logits, y):
    """Several classes: y (B, H, W) int; cross-entropy + soft Dice averaged
    over the classes (not the background), as the PyTorch side."""
    k = tf.shape(logits)[-1]
    ce = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits))
    p = tf.nn.softmax(logits)[..., 1:]
    t = tf.one_hot(y, k)[..., 1:]
    inter = tf.reduce_sum(p * t, axis=[0, 1, 2])
    union = tf.reduce_sum(p, axis=[0, 1, 2]) + tf.reduce_sum(t, axis=[0, 1, 2])
    return ce + tf.reduce_mean(1 - (2 * inter + 1) / (union + 1))


def _loss_ml(logits, y):
    """Overlapping classes: y (B, H, W, N) 0 / 1; binary cross-entropy on the
    logits of each class + soft Dice averaged over the classes."""
    bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
    p = tf.sigmoid(logits)
    inter = tf.reduce_sum(p * y, axis=[0, 1, 2])
    union = tf.reduce_sum(p, axis=[0, 1, 2]) + tf.reduce_sum(y, axis=[0, 1, 2])
    return bce + tf.reduce_mean(1 - (2 * inter + 1) / (union + 1))


def _counts_ml(logits, y):
    """(N, 4): tp, fp, fn, tn of each class."""
    pred, t = logits > 0, y > 0.5
    s = lambda v: tf.reduce_sum(tf.cast(v, tf.int64), axis=[0, 1, 2])
    return tf.stack([s(pred & t), s(pred & ~t), s(~pred & t), s(~pred & ~t)], 1)


def _counts(logits, y):
    """Confusion matrix (truth x prediction)."""
    if logits.shape[-1] == 1:
        pred = tf.cast(logits[..., 0] > 0, tf.int32)  # sigmoid(logits) > 0.5
        t, k = tf.cast(y[..., 0] > 0.5, tf.int32), 2
    else:
        pred, t, k = tf.argmax(logits, -1, output_type=tf.int32), y, logits.shape[-1]
    return tf.math.confusion_matrix(tf.reshape(t, [-1]), tf.reshape(pred, [-1]), num_classes=k, dtype=tf.int64)


def _arrays(pairs, n_classes=1, overlap=False, bits=False):
    x = np.stack([p[0] for p in pairs]).astype(np.float32) / 255.0
    if overlap:  # (B, H, W, N) one plane per class
        return x, np.stack([storage.multi_hot(p[1], n_classes, bits) for p in pairs]).transpose(0, 2, 3, 1).astype(np.float32)
    y = np.stack([p[1] for p in pairs])
    if n_classes == 1:
        return x, (y > 0).astype(np.float32)[..., None]
    return x, y.astype(np.int32)


def init_model(cfg, n_in: int, n_out: int = 1, overlap: bool = False):
    """The Keras model cfg["init_model"] with its weights (read in safe mode),
    to train further; its size replaces the one of the form."""
    name = cfg["init_model"]
    model = keras.models.load_model(storage.model_path(name), compile=False, safe_mode=True)
    shape_in, shape_out = model.input_shape, model.output_shape
    if shape_in[-1] != n_in:
        raise RuntimeError(f"{name} takes {shape_in[-1]} channel(s), the images of this dataset have {n_in}")
    try:
        meta = json.loads(storage.model_meta_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    was = bool((meta.get("config") or {}).get("overlap"))
    if shape_out[-1] != n_out or was != overlap:
        from .training import outputs_text
        raise RuntimeError(f"{name} gives {outputs_text(shape_out[-1], was)}, this training {outputs_text(n_out, overlap)}")
    try:
        cfg["base"], cfg["depth"] = meta["config"]["base"], meta["config"]["depth"]
    except (KeyError, TypeError):
        pass
    return model


def train(trainer, cfg, train_names, val_names, batch, rng):
    from .training import Counts

    tf.keras.utils.set_random_seed(cfg.get("seed", 0))
    n_in = cfg.get("in_channels", 3)
    from .training import out_channels
    nc = len(cfg.get("classes") or [0])
    overlap, bits = bool(cfg.get("overlap")), bool(cfg.get("mask_bits"))
    n_out = out_channels(nc, overlap)
    loss_fn = _loss_ml if overlap else _loss if nc == 1 else _loss_multi
    counts = _counts_ml if overlap else _counts
    if cfg.get("init_model"):
        model = init_model(cfg, n_in, n_out, overlap)
    else:
        model = build_unet(cfg["base"], cfg["depth"], in_channels=n_in, out_channels=n_out)
    bs = cfg["batch_size"]
    batches = (len(train_names) + bs - 1) // bs
    # cosine decay over the whole training, as the PyTorch side does per epoch
    sched = keras.optimizers.schedules.CosineDecay(cfg["lr"], decay_steps=max(cfg["epochs"] * batches, 1))
    opt = keras.optimizers.Adam(sched)

    @tf.function(reduce_retracing=True)
    def train_step(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = loss_fn(logits, y)
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss, counts(logits, y)

    @tf.function(reduce_retracing=True)
    def eval_step(x, y):
        logits = model(x, training=False)
        return loss_fn(logits, y), counts(logits, y)

    dev = info()["device_used"]
    trainer.set(state="running", device=f"TensorFlow {tf.__version__} · {dev}", n_train=len(train_names),
                n_val=len(val_names), images={"train": len(train_names), "val": len(val_names)}, params=int(model.count_params()), batches=batches,
                message=f"{len(train_names)} training images, {len(val_names)} validation images"
                        + (f", {nc} {'overlapping ' if overlap else ''}classes" if nc > 1 else ""))
    out_path = storage.MODELS / f"{cfg['model_name']}.keras"

    def save(best, history):
        tmp = storage.MODELS / f"{cfg['model_name']}.tmp.keras"
        model.save(tmp)
        tmp.replace(out_path)
        meta = trainer.meta(cfg, best, history)
        meta["config"] = {"in_channels": n_in, "out_channels": n_out, "base": cfg["base"], "depth": cfg["depth"],
                          "classes": cfg.get("classes"), "overlap": overlap}
        storage.model_meta_path(cfg["model_name"]).write_text(json.dumps(meta), encoding="utf-8")
        storage.remove_other_model_files(cfg["model_name"], keep=out_path)

    e0 = trainer.status.get("epoch0", 0)
    for epoch in range(e0 + 1, e0 + cfg["epochs"] + 1):
        rng.shuffle(train_names)
        tr = Counts()
        for b in range(batches):
            if trainer.stopping:
                break
            names = train_names[b * bs:(b + 1) * bs]
            x, y = _arrays(batch(names, cfg.get("augment", True)), nc, overlap, bits)
            loss, c = train_step(x, y)
            loss = float(loss)
            (tr.add_ml if overlap else tr.add_conf)(c.numpy(), loss, len(names))
            trainer.set(epoch=epoch, batch=b + 1, batch_loss=loss)
        if trainer.stopping:
            break
        va = Counts()
        for b in range(0, len(val_names), bs):
            names = val_names[b:b + bs]
            x, y = _arrays(batch(names, False), nc, overlap, bits)
            loss, c = eval_step(x, y)
            (va.add_ml if overlap else va.add_conf)(c.numpy(), float(loss), len(names))
        lr = float(sched(opt.iterations))
        trainer.end_epoch(epoch, tr, va, lr, save)
    return out_path


class KerasRunner:
    """Prediction with a Keras model: 512x512xN in [0, 1] -> (H, W) bool mask."""

    def __init__(self, path):
        # safe_mode (the default) refuses Lambda layers: a dropped file cannot run code
        self.model = keras.models.load_model(path, compile=False)

    def raw(self, x_hwc):
        """The outputs of the network, (C, H, W) float32."""
        return np.moveaxis(np.asarray(self.model(x_hwc[None], training=False))[0], -1, 0).astype(np.float32)

    def __call__(self, x_hwc, threshold):
        """Bool mask for one output; classes (uint8 0..N) for N + 1 outputs."""
        out = np.asarray(self.model(x_hwc[None], training=False))[0]
        if out.shape[-1] > 1:
            return out.argmax(-1).astype(np.uint8)
        out = out[..., 0]
        if out.min() < 0 or out.max() > 1:  # logits (ours), else already probabilities
            out = 1 / (1 + np.exp(-out))
        return out > threshold


def load(path):
    r = KerasRunner(path)
    m = r.model
    first = next((l for l in m.layers if isinstance(l, layers.Conv2D)), None)
    cfg = {"base": first.filters if first else None, "in_channels": m.input_shape[-1],
           "out_channels": m.output_shape[-1]}
    return r, cfg
