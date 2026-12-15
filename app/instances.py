"""Objects in channels: interchangeable classes ("deep coloring").

A group of interchangeable classes (e.g. Cell A, Cell B, Cell C) holds the
objects of one kind, each in one of the classes, two objects that touch or
overlap never in the same one: each connected component of a class is then
one object, with its whole shape (overlapping classes keep the part under
another object). Which class an object has does not matter, and nothing in
the image could tell it: at each batch of the training, each object of the
truth takes the class the network gives it most already, unless a neighbor
has taken it; the loss then only asks the network to keep each object in one
class and neighbors apart (after Kulikov et al. 2018, Instance segmentation
by deep coloring).

Without such classes (any model of the objects, even of one class), touching
or overlapping objects of a mask are split by shape (split_shapes): watershed
on the distance to the background, then a circle fitted on the outer edge of
each piece gives back the part hidden under its neighbor.
"""
import colorsys

import numpy as np
from scipy import ndimage

GAP = 2  # px: objects closer than this are neighbors


def parse_groups(groups, n: int) -> list:
    """[[1, 2, 3], [4, 5, 6]] (1-based classes) -> checked, 0-based."""
    out, seen = [], set()
    for g in groups or []:
        g = [int(k) for k in g]
        if len(g) < 2:
            raise ValueError("A group of interchangeable classes has at least 2 classes")
        for k in g:
            if not 1 <= k <= n:
                raise ValueError(f"No class {k}: the dataset has {n}")
            if k in seen:
                raise ValueError(f"Class {k} is in two groups")
            seen.add(k)
        out.append([k - 1 for k in g])
    return out


def _objects(planes: np.ndarray, group: list):
    """The objects of a group in a (N, H, W) bool target: per class, a label
    image of its connected components (ids global to the group), and the
    class each object has."""
    labs, cls, off = {}, [], 0
    for c in group:
        lab, n = ndimage.label(planes[c])
        labs[c] = np.where(lab > 0, lab + off, 0)
        cls += [c] * n
        off += n
    return labs, np.array(cls, int)


def _neighbors(labs: dict, n: int) -> list:
    """Pairs of objects of a group closer than GAP px (or overlapping)."""
    near = [set() for _ in range(n + 1)]
    for c, lab in labs.items():
        grown = ndimage.grey_dilation(lab, size=2 * GAP + 1)
        for d, other in labs.items():
            on = (grown > 0) & (other > 0) & (grown != other)
            if not on.any():
                continue
            for a, b in set(zip(grown[on].tolist(), other[on].tolist())):
                near[a].add(b)
                near[b].add(a)
    return near


def recolor(target: np.ndarray, prob: np.ndarray, groups: list) -> np.ndarray:
    """target: (N, H, W) 0 / 1 of one image, prob: (N, H, W) the sigmoids of
    the network. Each object of each group goes to the class of the group the
    network gives it most, unless a neighbor already took it (objects taken
    from the most certain); returns the new target."""
    t = target.copy()
    planes = target > 0.5
    for group in groups:
        labs, cls = _objects(planes, group)
        n = len(cls)
        if n == 0:
            continue
        # mean probability of each class of the group over each object
        score = np.zeros((n + 1, len(group)))
        size = np.zeros(n + 1)
        for c, lab in labs.items():
            flat = lab.ravel()
            size += np.bincount(flat, minlength=n + 1)
            if prob is not None:
                for j, g in enumerate(group):
                    score[:, j] += np.bincount(flat, weights=prob[g].ravel(), minlength=n + 1)
        score = score / np.maximum(size, 1)[:, None]
        near = _neighbors(labs, n)
        new = np.zeros(n + 1, int)
        if prob is None:
            # by position: from the top (then the left), each object takes the
            # first class of the group its neighbors have not taken
            cy = np.zeros(n + 1)
            cx = np.zeros(n + 1)
            for c, lab in labs.items():
                ys, xs = np.nonzero(lab)
                cy += np.bincount(lab[ys, xs], weights=ys, minlength=n + 1)
                cx += np.bincount(lab[ys, xs], weights=xs, minlength=n + 1)
            cy, cx = cy / np.maximum(size, 1), cx / np.maximum(size, 1)
            order = sorted(range(1, n + 1), key=lambda i: (cy[i], cx[i]))
            rank = lambda i: range(len(group))
        else:
            order = sorted(range(1, n + 1), key=lambda i: -score[i].max())
            rank = lambda i: np.argsort(-score[i])
        for i in order:
            taken = {new[k] for k in near[i] if new[k]}
            free = [j for j in rank(i) if group[j] + 1 not in taken]
            new[i] = group[free[0]] + 1 if free else cls[i - 1] + 1
        for g in group:
            t[g] = 0
        for c, lab in labs.items():
            ys, xs = np.nonzero(lab)
            dest = new[lab[ys, xs]] - 1
            for g in group:
                sel = dest == g
                t[g][ys[sel], xs[sel]] = 1
    return t


def split_shapes(fg: np.ndarray, min_size: int = 30, min_dist: int = 8) -> list:
    """Touching or overlapping roundish objects of a mask (bool, at 512 x 512)
    -> one mask each: watershed on the distance map (a seed per local maximum
    at least 4 px inside, min_dist apart), then on each piece a circle fitted by
    least squares on the outer edge of the mask it touches, kept within the
    mask: the whole object, also under its neighbor (pieces with too little
    edge, or a circle that does not fit them, stay as they are)."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    fg = np.asarray(fg, bool)
    if not fg.any():
        return []
    dist = ndimage.distance_transform_edt(fg)
    lab, _ = ndimage.label(fg)
    pk = peak_local_max(dist, min_distance=min_dist, labels=lab, threshold_abs=4, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    # components without a seed (thin ones) stay whole
    seeded = np.unique(lab[markers > 0])
    rest = np.isin(lab, seeded, invert=True) & fg
    seg = watershed(-dist, markers, mask=fg & ~rest)
    edge = fg & ~ndimage.binary_erosion(fg, border_value=1)  # outer edge of the mask
    out = []
    pieces = [seg == i for i in range(1, len(pk) + 1)]
    rl, rn = ndimage.label(rest)
    pieces += [rl == i for i in range(1, rn + 1)]
    for piece in pieces:
        area = piece.sum()
        if area < max(min_size, 1):
            continue
        shape = piece
        ys, xs = np.nonzero(ndimage.binary_dilation(piece) & edge)
        if len(xs) >= 12:
            # circle x2 + y2 + D x + E y + F = 0, by least squares
            A = np.c_[xs, ys, np.ones(len(xs))]
            D, E, F = np.linalg.lstsq(A, -(xs ** 2 + ys ** 2).astype(float), rcond=None)[0]
            cx, cy = -D / 2, -E / 2
            r2 = cx ** 2 + cy ** 2 - F
            if 16 < r2 < 0.25 * fg.size:
                r = np.sqrt(r2)
                y0, y1 = max(int(cy - r) - 1, 0), min(int(cy + r) + 2, fg.shape[0])
                x0, x1 = max(int(cx - r) - 1, 0), min(int(cx + r) + 2, fg.shape[1])
                if y0 < y1 and x0 < x1:
                    yy, xx = np.mgrid[y0:y1, x0:x1]
                    full = np.zeros_like(fg)
                    full[y0:y1, x0:x1] = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r2) & fg[y0:y1, x0:x1]
                    if (full & piece).sum() > 0.7 * area:
                        shape = full | piece
        out.append(shape)
    return out


def planes_of(mask: np.ndarray, n_classes: int, overlap: bool) -> np.ndarray:
    """A predicted mask -> (N, H, W) bool, one plane per class: bits with
    overlapping classes, 0..N otherwise (255 = the one class)."""
    m = np.asarray(mask, np.uint8)
    if overlap:
        return np.stack([(m >> c) & 1 for c in range(n_classes)]).astype(bool)
    if n_classes == 1:
        return (m > 0)[None]
    return np.stack([m == c + 1 for c in range(n_classes)])


METHODS = ("channels", "shapes")


def objects(mask: np.ndarray, groups: list, n_classes: int = None, min_size: int = 30, method: str = "channels"):
    """The objects of a predicted mask: (N, H, W) planes, or (H, W) bits of
    overlapping classes. "channels": the connected components of each class
    (with interchangeable classes, one object each); "shapes": the objects of
    each group of interchangeable classes (their union), and of each class in
    no group, split by shape (split_shapes). Returns [(mask, class 0-based,
    group index or None)], the class of a split object the one it is most in."""
    planes = planes_of(mask, n_classes, True) if np.ndim(mask) == 2 else np.asarray(mask, bool)
    in_group = {c: gi for gi, g in enumerate(groups) for c in g}
    out = []
    if method == "shapes":
        sets = [(gi, list(g)) for gi, g in enumerate(groups)]
        sets += [(None, [c]) for c in range(len(planes)) if c not in in_group]
        for gi, cs in sets:
            for m in split_shapes(np.any(planes[cs], axis=0), min_size):
                c = cs[int(np.argmax([(planes[k] & m).sum() for k in cs]))]
                out.append((m, c, gi))
        return out
    for c in range(len(planes)):
        lab, n = ndimage.label(planes[c])
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        for i in range(1, n + 1):
            if sizes[i] >= min_size:
                out.append((lab == i, c, in_group.get(c)))
    return out


def _boxes(masks: list):
    """The pixels (flat indices, sorted) and bounding box of each mask."""
    idx, box = [], np.zeros((len(masks), 4), int)
    for k, m in enumerate(masks):
        m = np.asarray(m, bool)
        f = np.flatnonzero(m)
        idx.append(f)
        if f.size:
            r, c = np.divmod(f, m.shape[-1])
            box[k] = r.min(), r.max(), c.min(), c.max()
        else:
            box[k] = 1, 0, 1, 0  # empty: overlaps nothing
    return idx, box


def match(pred: list, truth: list):
    """Objects found: greedy matching by IoU > 0.5 of the predicted masks with
    the true ones (each true object, in turn, takes the free predicted one it
    overlaps most). Returns (tp, fp, fn, IoUs of the matches). Only objects
    whose boxes overlap are compared, on their pixels: hundreds of objects
    (a confluent image) take a fraction of a second."""
    if not pred or not truth:
        return 0, len(pred), len(truth), []
    pi, pb = _boxes(pred)
    ti, tb = _boxes(truth)
    free = np.ones(len(pred), bool)
    ious = []
    for t, (r0, r1, c0, c1) in zip(ti, tb):
        near = np.flatnonzero(free & (pb[:, 0] <= r1) & (pb[:, 1] >= r0) & (pb[:, 2] <= c1) & (pb[:, 3] >= c0))
        best, bj = 0.0, None
        for j in near:
            inter = np.intersect1d(t, pi[j], assume_unique=True).size
            if inter:
                iou = inter / (t.size + pi[j].size - inter)
                if iou > best:
                    best, bj = iou, j
        if best > 0.5:
            free[bj] = False
            ious.append(best)
    return len(ious), len(pred) - len(ious), len(truth) - len(ious), ious


def correct(a: list, b: np.ndarray, min_size: int = 30):
    """The objects of a model A (overlapping objects) corrected by a model B
    that gives one blob per object, only where no other object lies over it.
    Each connected component of B goes to the object of A it shares most
    pixels with, which takes it (union); the other objects of A lose its
    pixels: an object A cut into pieces becomes one again. Two components of
    B in one object of A both go to it. A component touching no object of A
    is a new object. a: masks; b: (H, W) bool. Returns ([(mask, index in a,
    None for a new object)], number of components of B, number of them that
    joined pieces of A), the objects under min_size left out."""
    lab, n = ndimage.label(b)
    masks = [np.asarray(m, bool).copy() for m in a]
    new, joined = [], 0
    counts = np.stack([np.bincount(lab[m], minlength=n + 1) for m in masks]) if masks and n else None
    for j, sl in enumerate(ndimage.find_objects(lab), start=1):
        comp = lab[sl] == j
        col = counts[:, j] if counts is not None else np.zeros(0, int)
        if not col.size or not col.max():
            new.append((sl, comp))
            continue
        win = int(np.argmax(col))
        others = [k for k in np.flatnonzero(col) if k != win]
        joined += bool(others)
        for k in others:
            masks[k][sl] &= ~comp
        masks[win][sl] |= comp
    out = [(m, k) for k, m in enumerate(masks) if m.sum() >= min_size]
    for sl, comp in new:
        if comp.sum() >= min_size:
            m = np.zeros(b.shape, bool)
            m[sl] = comp
            out.append((m, None))
    return out, n, joined


def colors(n: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    hues = (np.arange(n) * 0.618034 + rng.uniform()) % 1.0
    return [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h, 0.75, 1.0)) for h in hues]


def picture(masks: list, shape) -> np.ndarray:
    """(H, W, 4) RGBA: each object in its color (mixed where they overlap),
    its outline white; transparent background."""
    acc = np.zeros(shape + (3,), np.float32)
    cnt = np.zeros(shape, np.float32)
    edge = np.zeros(shape, bool)
    for m, c in zip(masks, colors(len(masks))):
        acc[m] += c
        cnt[m] += 1
        edge |= m & ~ndimage.binary_erosion(m)
    rgba = np.zeros(shape + (4,), np.uint8)
    on = cnt > 0
    rgba[on, :3] = (acc[on] / cnt[on, None]).astype(np.uint8)
    rgba[on, 3] = 255
    rgba[edge, :3] = 255
    return rgba
