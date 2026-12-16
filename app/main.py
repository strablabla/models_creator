"""FastAPI app: datasets & annotation, training, inference.

Started by launch.py (the Desktop icon), or: uv run launch.py --console
"""
import io
import json
import shutil
from pathlib import Path
from typing import List

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from . import inference, lifecycle, netaccess, nnunet_backend, settings, storage, sysinfo, tracking, volumes
from .training import pick_device, trainer

STATIC = Path(__file__).resolve().parent.parent / "static"
class RevalidatedStatic(StaticFiles):
    """Without Cache-Control, browsers keep the scripts and styles for a while
    without asking: after an update, the new index.html then runs with the old
    JavaScript. "no-cache" makes them ask each time (a 304 when unchanged)."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app = FastAPI(title="Models creator")
app.mount("/static", RevalidatedStatic(directory=STATIC), name="static")
app.add_middleware(netaccess.AccessCheck)  # this computer only, unless Settings > Network says open
lifecycle.start()  # started by the Desktop icon: stops once no page is open (Settings > Stop when closed)

NO_CACHE = {"Cache-Control": "no-store"}


def _guard(fn, *a):
    try:
        return fn(*a)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, f"Not found: {e}")
    except FileExistsError as e:
        raise HTTPException(409, f"Already exists: {e}")


def _png(path: Path, size: int | None = None):
    if not path.exists():
        raise HTTPException(404, "Not found")
    if not size:
        return FileResponse(path, media_type="image/png", headers=NO_CACHE)
    img = Image.open(path)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    if img.mode == "L":
        img.save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png", headers=NO_CACHE)
    img.convert("RGB").save(buf, "JPEG", quality=80)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=NO_CACHE)


@app.get("/", response_class=HTMLResponse)
def index():
    # revalidated like the scripts: an old page kept by the browser with the new
    # scripts misses the elements they look for (Annotation then stays empty)
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})


@app.get("/api/info")
def info():
    """For the header: framework of new trainings and where it computes."""
    fw = settings.get()["framework"]
    if fw == "tensorflow":
        import os, sys
        if "app.tf_backend" in sys.modules:
            device = sys.modules["app.tf_backend"].info()["device_used"]
        else:  # no GPU for TensorFlow on native Windows; elsewhere, unknown until loaded
            device = "CPU" if os.name == "nt" else None
    else:
        device = "GPU" if pick_device().type == "cuda" else "CPU"
    return {"framework": fw, "device": device, "size": storage.SIZE}


@app.get("/api/system")
def system_info():
    return sysinfo.everything()


@app.get("/api/system/live")
def system_live():
    """Polled by the Info tab: GPU load, VRAM in use, free RAM."""
    return {"gpus": sysinfo.nvidia_gpus(), "system": sysinfo.system()}


# ---------------- datasets ----------------

@app.get("/api/datasets")
def datasets():
    return storage.list_datasets()


# ---------------- test sets of data_examples/tests ----------------

TESTS = Path(__file__).resolve().parent.parent / "data_examples" / "tests"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _test_images(d: Path):
    """The images of a test set: its imgs/ folder, or the folder itself."""
    src = d / "imgs" if (d / "imgs").is_dir() else d
    return sorted(f for f in src.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXT)


@app.get("/api/test-sets")
def test_sets():
    """The folders of data_examples/tests holding images, one level down
    (tests/<set>) or two (tests/<species>/<set>)."""
    out = []
    if not TESTS.is_dir():
        return out
    for d in sorted(TESTS.iterdir()):
        if not d.is_dir():
            continue
        sets = [d] if (d / "imgs").is_dir() else [s for s in sorted(d.iterdir()) if s.is_dir()]
        for s in sets:
            n = len(_test_images(s))
            if n:
                rel = s.relative_to(TESTS).as_posix()
                out.append({"path": rel, "group": d.name if s != d else "", "name": s.name, "count": n,
                            "files": [f.name for f in _test_images(s)]})
    return out


@app.get("/api/test-sets/{path:path}/image/{file}")
def test_set_image(path: str, file: str):
    d = (TESTS / path).resolve()
    if not d.is_relative_to(TESTS.resolve()) or not d.is_dir():
        raise HTTPException(404, "No such test set")
    f = next((f for f in _test_images(d) if f.name == file), None)
    if f is None:
        raise HTTPException(404, f"No image {file!r}")
    return FileResponse(f)


@app.post("/api/datasets/{name}/files")
async def upload_files(name: str, files: List[UploadFile] = File(...), kinds: List[str] = Form(...)):
    """One batch of a dropped folder. kinds[i] is 'img' or 'mask'."""
    _guard(storage.check_name, name)
    if volumes.dataset_dir(name).exists():
        raise HTTPException(409, f"A 3D dataset is already named {name!r}")
    if len(kinds) != len(files):
        raise HTTPException(400, "files/kinds")
    saved, errors = [], []
    for f, kind in zip(files, kinds):
        data = await f.read()
        try:
            if kind == "mask":
                storage.save_uploaded_mask(name, f.filename, data)
            else:
                saved.append(storage.save_image(name, f.filename, data))
        except Exception as e:
            errors.append(f"{f.filename} : {e}")
    return {"saved": saved, "errors": errors}


@app.post("/api/datasets/{name}/finalize")
def finalize(name: str):
    return _guard(storage.finalize, name)


@app.delete("/api/datasets/{name}")
def delete_dataset(name: str):
    _guard(storage.delete_dataset, name)
    return {"ok": True}


@app.post("/api/datasets/{name}/rename")
def rename_dataset(name: str, new_name: str = Body(..., embed=True)):
    _guard(storage.rename_dataset, name, new_name)
    return {"ok": True}


@app.get("/api/datasets/{name}/items")
def items(name: str):
    return _guard(storage.list_items, name)


@app.put("/api/datasets/{name}/review/{item}")
def review_item(name: str, item: str, to_review: bool = Body(..., embed=True)):
    """Annotation: a predicted mask checked (false), or to check again (true)."""
    _guard(storage.mark_review, name, [item], to_review)
    return {"ok": True}


@app.get("/api/datasets/{name}/classes")
def dataset_classes(name: str):
    d = _guard(storage.dataset_dir, name)
    if not d.exists():
        raise HTTPException(404, "Not found")
    return storage.read_classes(d)


@app.put("/api/datasets/{name}/classes")
def put_dataset_classes(name: str, classes: list = Body(..., embed=True)):
    return _guard(storage.set_classes, name, classes)


@app.get("/api/datasets/{name}/overlap")
def dataset_overlap(name: str):
    d = _guard(storage.dataset_dir, name)
    if not d.exists():
        raise HTTPException(404, "Not found")
    return {"overlap": storage.read_overlap(d)}


@app.put("/api/datasets/{name}/overlap")
def put_dataset_overlap(name: str, overlap: bool = Body(..., embed=True)):
    """Annotation: overlapping classes on (one bit per class) or off."""
    return _guard(storage.set_overlap, name, overlap)


@app.put("/api/datasets/{name}/classes_file")
def put_classes_file(name: str, data: dict | list = Body(...)):
    """Data: the classes.json of a dropped folder, before its masks are paired."""
    return _guard(storage.import_classes_file, name, data)


@app.post("/api/datasets/{name}/classes/remove")
def remove_dataset_class(name: str, index: int = Body(..., embed=True)):
    """Annotation: removes class `index` (1-based) and its pixels from every mask."""
    return _guard(storage.remove_class, name, index)


@app.get("/api/datasets/{name}/image/{item}")
def get_image(name: str, item: str, size: int | None = None):
    d = _guard(storage.dataset_dir, name)
    _guard(storage.check_name, item)
    return _png(d / "imgs" / f"{item}.png", size)


@app.get("/api/datasets/{name}/mask/{item}")
def get_mask(name: str, item: str, size: int | None = None):
    d = _guard(storage.dataset_dir, name)
    _guard(storage.check_name, item)
    p = d / "masks" / f"{item}.png"
    if not p.exists() and (d / "imgs" / f"{item}.png").exists():
        Image.new("L", (storage.SIZE, storage.SIZE), 0).save(p)
    return _png(p, size)


@app.put("/api/datasets/{name}/mask/{item}")
async def put_mask(name: str, item: str, file: UploadFile = File(...)):
    _guard(storage.write_mask, name, item, await file.read())
    return {"ok": True}


@app.delete("/api/datasets/{name}/items/{item}")
def delete_item(name: str, item: str):
    _guard(storage.delete_item, name, item)
    return {"ok": True}


# ---------------- 3D datasets (nnU-Net) ----------------

def _volume_response(arr):
    return Response(volumes.packed(arr), media_type="application/octet-stream",
                    headers={**NO_CACHE, "Content-Encoding": "gzip", "X-Shape": ",".join(map(str, arr.shape))})


@app.get("/api/volumes")
def volume_datasets():
    return volumes.list_datasets()


@app.post("/api/volumes/{name}/files")
async def upload_volume_files(name: str, files: List[UploadFile] = File(...), kinds: List[str] = Form(...),
                              paths: List[str] = Form(...)):
    """One batch of a dropped folder. kinds[i] is 'img' or 'mask', paths[i]
    the path under imgs/ (or masks/): vol1.tif, or vol1/slice_001.png..."""
    _guard(storage.check_name, name)
    if storage.dataset_dir(name).exists():
        raise HTTPException(409, f"A 2D dataset is already named {name!r}")
    if not (len(kinds) == len(files) == len(paths)):
        raise HTTPException(400, "files/kinds/paths")
    errors = []
    for f, kind, rel in zip(files, kinds, paths):
        try:
            volumes.save_upload(name, kind, rel, await f.read())
        except Exception as e:
            errors.append(f"{f.filename}: {e}")
    return {"errors": errors}


@app.post("/api/volumes/{name}/finalize")
def finalize_volumes(name: str):
    return _guard(volumes.finalize, name)


@app.delete("/api/volumes/{name}")
def delete_volume_dataset(name: str):
    _guard(volumes.delete_dataset, name)
    return {"ok": True}


@app.post("/api/volumes/{name}/rename")
def rename_volume_dataset(name: str, new_name: str = Body(..., embed=True)):
    if storage.dataset_dir(new_name).exists():
        raise HTTPException(409, f"A 2D dataset is already named {new_name!r}")
    _guard(volumes.rename_dataset, name, new_name)
    return {"ok": True}


@app.get("/api/volumes/{name}/items")
def volume_items(name: str):
    d = _guard(volumes.dataset_dir, name)
    return {"items": _guard(volumes.list_items, name), "classes": volumes.read_meta(d)["classes"]}


@app.put("/api/volumes/{name}/classes")
def volume_classes(name: str, classes: list = Body(..., embed=True)):
    return _guard(volumes.set_classes, name, classes)


@app.put("/api/volumes/{name}/review/{item}")
def review_volume(name: str, item: str, to_review: bool = Body(..., embed=True)):
    _guard(volumes.set_review, name, item, to_review)
    return {"ok": True}


@app.get("/api/volumes/{name}/image/{item}")
def volume_image(name: str, item: str):
    d = _guard(volumes.dataset_dir, name)
    return _volume_response(_guard(volumes.display_volume, d, item))


@app.get("/api/volumes/{name}/labels/{item}")
def volume_labels(name: str, item: str):
    d = _guard(volumes.dataset_dir, name)
    return _volume_response(_guard(volumes.labels, d, item))


@app.get("/api/volumes/{name}/mesh/{item}")
def volume_mesh(name: str, item: str):
    """Surfaces of the saved labels, for the 3D view."""
    d = _guard(volumes.dataset_dir, name)
    return _guard(volumes.meshes, d, item)


@app.put("/api/volumes/{name}/labels/{item}")
async def put_volume_labels(name: str, item: str, request: Request):
    body = await request.body()
    _guard(volumes.write_labels, name, item, body, request.headers.get("content-encoding"))
    return {"ok": True}


@app.get("/api/volumes/{name}/thumb/{item}")
def volume_thumb(name: str, item: str, size: int = 128):
    d = _guard(volumes.dataset_dir, name)
    return Response(_guard(volumes.thumbnail, d, item, size), media_type="image/png", headers=NO_CACHE)


@app.delete("/api/volumes/{name}/items/{item}")
def delete_volume_item(name: str, item: str):
    _guard(volumes.delete_item, name, item)
    return {"ok": True}


# ---------------- training ----------------

class TrainConfig(BaseModel):
    dataset: str
    model_name: str
    epochs: int = Field(30, ge=1, le=5000)
    batch_size: int = Field(4, ge=1, le=64)
    lr: float = Field(1e-3, gt=0, le=1)
    val_split: float = Field(0.2, ge=0, le=0.9)
    base: int = Field(16, ge=4, le=128)
    depth: int = Field(4, ge=1, le=6)
    augment: bool = True
    only_annotated: bool = True
    seed: int = 0
    skip_to_review: bool = True    # leave out the predicted masks not yet verified
    init_model: str | None = None  # start from the weights of this model instead of random ones
    task: str = "segmentation"  # 2D: "segmentation" (a mask) or "tracking" (U-Net tracking)
    overlap: bool = False  # 2D, several classes: a sigmoid per class (always so when the masks overlap)
    groups: list[list[int]] | None = None  # interchangeable classes (1-based), e.g. [[1, 2, 3], [4, 5, 6]]
    framework: str | None = None  # default: the one chosen in Settings; "nnunet" for a 3D dataset
    # nnU-Net only
    configuration: str = "3d_fullres"
    iterations: int = Field(250, ge=1, le=10000)
    val_iterations: int = Field(50, ge=1, le=10000)
    sparse: bool = False           # slices without any label are ignored, not background
    final_validation: bool = True  # Dice on the whole validation volumes at the end


@app.post("/api/train")
def train(cfg: TrainConfig):
    if cfg.task not in ("segmentation", "tracking"):
        raise HTTPException(400, "task must be segmentation or tracking")
    try:
        trainer.start(cfg.model_dump())
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.get("/api/train/status")
def train_status():
    return trainer.snapshot()


@app.post("/api/train/stop")
def train_stop():
    trainer.stop()
    return {"ok": True}


# ---------------- models ----------------

@app.get("/api/models")
def models():
    out = []
    for p in sorted(storage.list_model_files(), key=lambda p: -p.stat().st_mtime):
        if p.suffix == storage.NNUNET:
            try:
                out.append(nnunet_backend.model_summary(p))
            except Exception:
                out.append({"name": p.stem, "file": p.name, "framework": "nnunet", "size_mb": None})
            continue
        try:
            out.append(inference.model_summary(p))
        except Exception:
            out.append({"name": p.stem, "file": p.name, "size_mb": round(p.stat().st_size / 1e6, 1),
                        "framework": "tensorflow" if p.suffix in (".keras", ".h5") else "pytorch"})
    return out


@app.post("/api/models")
async def upload_model(file: UploadFile = File(...)):
    """A PyTorch (.pt, .pth) or Keras (.keras, .h5) model, or a zipped nnU-Net
    model folder, checked by loading it."""
    stem = storage.clean_stem(file.filename)
    ext = Path(file.filename).suffix.lower()
    if ext == ".zip":
        tmp = storage.MODELS / f"{stem}.upload.zip"
        with tmp.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        try:
            s = nnunet_backend.import_zip(stem, tmp)
        except Exception as e:
            raise HTTPException(400, f"This file is not a readable nnU-Net model: {e}")
        finally:
            tmp.unlink(missing_ok=True)
        return {"name": stem, "kind": "nnU-Net", "framework": "nnunet", "summary": s}
    if ext not in storage.MODEL_EXTS:
        raise HTTPException(400, "A .pt, .pth, .keras, .h5 file, or a .zip of an nnU-Net model, is needed")
    if ext == ".pth":
        ext = ".pt"
    tmp = storage.MODELS / f"{stem}.upload{ext}"
    with tmp.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    try:
        _, info_ = inference.load_model(tmp)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, f"This file is not a readable model: {e}")
    dest = storage.MODELS / f"{stem}{ext}"
    tmp.replace(dest)
    storage.remove_other_model_files(stem, keep=dest)
    return {"name": stem, "kind": info_.get("kind"), "framework": info_.get("framework")}


@app.get("/api/models/{name}/history")
def model_history(name: str):
    """A saved model's training: its epochs, best one and settings."""
    return _guard(inference.model_history, name)


@app.get("/api/models/{name}/download")
def download_model(name: str):
    p = _guard(storage.model_path, name)
    if p.is_dir():
        z = nnunet_backend.zip_model(p)
        return FileResponse(z, filename=z.name, media_type="application/zip")
    return FileResponse(p, filename=p.name, media_type="application/octet-stream")


@app.delete("/api/models/{name}")
def delete_model(name: str):
    _guard(storage.delete_model, name)
    return {"ok": True}


# ---------------- settings ----------------

@app.post("/api/alive")
def alive():
    """An open page says it is there, every 15 s (lifecycle.py: the server
    stops once no page has been open for Settings > idle_stop seconds)."""
    lifecycle.alive()
    return {"ok": True, "watching": lifecycle.enabled()}


@app.post("/api/shutdown")
def shutdown():
    """The Quit button: answer, then end the process (and with it uv and the
    hidden cmd started by the Desktop shortcut). A running training stops
    there; its best model is already saved after each epoch."""
    import os
    import threading
    trainer.stop()
    threading.Timer(0.5, os._exit, args=(0,)).start()
    return {"ok": True}


@app.get("/api/settings")
def get_settings():
    return settings.get()


@app.put("/api/settings")
def put_settings(request: Request, changes: dict = Body(...)):
    if "network" in changes and changes["network"] != settings.network() \
            and not netaccess.is_local(request.client.host if request.client else None):
        raise HTTPException(403, "Network access can only be changed on the computer the application runs on.")
    if "copy_dir" in changes and changes["copy_dir"] != settings.get()["copy_dir"] \
            and not netaccess.is_local(request.client.host if request.client else None):
        raise HTTPException(403, "The copy folder can only be changed on the computer the application runs on.")
    try:
        new = settings.update(changes)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if "threads" in changes:
        from .training import apply_torch_threads
        apply_torch_threads()
    return new


@app.get("/api/network")
def get_network(request: Request):
    """For Settings > Network: the addresses other computers can use."""
    port = request.url.port or 80
    names = [netaccess.socket.gethostname()] + netaccess.lan_addresses()
    return {
        "mode": settings.network(),
        "listens_on_all": netaccess.listens_on_all(),
        "client_is_local": netaccess.is_local(request.client.host if request.client else None),
        "urls": [f"http://{n}:{port}/" for n in names],
    }


# ---------------- inference ----------------

@app.post("/api/inference/sessions")
def new_session():
    return {"id": inference.new_session()}


@app.post("/api/inference/sessions/{sid}/predict")
async def predict(sid: str, model: str = Form(...), threshold: float = Form(0.5),
                  thresholds: str = Form(""), files: List[UploadFile] = File(...)):
    """thresholds: JSON list, one per class of a model of overlapping classes."""
    try:
        path = storage.model_path(model)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Model not found")
    data = [(f.filename, await f.read()) for f in files]
    try:
        th = json.loads(thresholds) if thresholds else None
        if th is not None and not (isinstance(th, list) and all(isinstance(t, (int, float)) for t in th)):
            raise HTTPException(400, "thresholds: a list of numbers")
    except ValueError:
        raise HTTPException(400, "thresholds: a list of numbers")
    try:
        return inference.run_on_files(sid, path, threshold, data, th)
    except FileNotFoundError:
        raise HTTPException(404, "Session not found")
    except Exception as e:
        raise HTTPException(400, f"Prediction failed: {e}")


@app.get("/api/inference/sessions/{sid}/{kind}/{item}")
def session_file(sid: str, kind: str, item: str, size: int | None = None):
    if kind not in ("imgs", "masks", "tracks", "instances", "combined"):
        raise HTTPException(404)
    d = _guard(inference.session_dir, sid)
    _guard(storage.check_name, item)
    return _png(d / kind / f"{item}.png", size)


@app.post("/api/inference/sessions/{sid}/instances")
def separate_instances(sid: str, min_size: int = Body(30), method: str = Body("channels")):
    """The objects of the predicted masks: the connected components of each
    class ("channels"), or touching objects split by shape ("shapes")."""
    return _guard(inference.separate_session, sid, min_size, method)


@app.post("/api/inference/sessions/{sid}/combine")
def combine_instances(sid: str, other: str = Body(...), min_size: int = Body(30), method: str = Body("channels")):
    """The objects of this session (model A) corrected by `other`: the same
    images predicted by a model B of the parts of objects no other covers."""
    _guard(inference.session_dir, other)
    return _guard(inference.combine_sessions, sid, other, min_size, method)


@app.get("/api/inference/sessions/{sid}/zip")
def session_zip(sid: str):
    data = _guard(inference.zip_session, sid)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="predictions_{sid}.zip"'})


@app.post("/api/inference/sessions/{sid}/to_dataset")
def session_to_dataset(sid: str, dataset: str = Body(..., embed=True)):
    """Predicted masks become annotations to correct (same 512x512 format)."""
    d = _guard(inference.session_dir, sid)
    ds = _guard(storage.dataset_dir, dataset)
    have, n_in = storage.channels_of(ds), storage.channels_of(d)
    if have is not None and n_in is not None and have != n_in:
        raise HTTPException(400, f"These images have {n_in} channel(s), those of {dataset!r} {have}")
    # the classes of the model: a dataset of one class takes them, one of
    # several must have as many
    # overlapping classes (bits): the dataset must allow them, or takes them
    # when it has one class; predictions of one class per pixel go to a
    # dataset of overlapping classes as they are (each class its bit)
    got, got_ov = inference.session_classes(d), storage.read_overlap(d)
    classes = storage.read_classes(ds) if ds.exists() else [storage.default_class(1)]
    ds_ov = storage.read_overlap(ds) if ds.exists() else False
    if len(got) > 1 and len(classes) == 1:
        classes, ds_ov = got, got_ov or ds_ov
    elif len(got) > 1 and len(got) != len(classes):
        raise HTTPException(400, f"The model gives {len(got)} classes, the dataset {dataset!r} has {len(classes)}")
    elif got_ov and not ds_ov:
        raise HTTPException(400, f"The model gives overlapping classes, the dataset {dataset!r} one class per pixel: "
                                 "turn on \"Overlapping classes\" for it in Annotation, or choose another dataset")
    (ds / "imgs").mkdir(parents=True, exist_ok=True)
    (ds / "masks").mkdir(exist_ok=True)
    if ds_ov and not storage.read_overlap(ds):
        storage.set_overlap(dataset, True)  # its masks (0 / 255) become bits first
    if len(classes) > 1 or ds_ov:
        storage.write_classes(ds, classes, overlap=ds_ov)
    added = []
    for p in (d / "imgs").glob("*.png"):
        raw = np.asarray(Image.open(d / "masks" / p.name).convert("L").resize((storage.SIZE, storage.SIZE), Image.NEAREST))
        if got_ov:
            cls = storage.bits_map(raw, len(classes))
        elif ds_ov:
            c = storage.class_map(raw).astype(np.int32)
            cls = np.where(c > 0, np.left_shift(1, np.maximum(c - 1, 0)), 0).astype(np.uint8)
        else:
            cls = storage.class_map(raw)
        mask = storage.mask_png(cls, len(classes), ds_ov)
        npy = p.with_suffix(".npy")
        if npy.exists():  # N channels: the channels, and their picture
            chans = storage.resize_channels(np.load(npy))
            np.save(ds / "imgs" / npy.name, chans)
            storage.composite(chans).save(ds / "imgs" / p.name)
        else:
            img = Image.open(p).convert("RGB").resize((storage.SIZE, storage.SIZE), Image.BILINEAR)
            img.save(ds / "imgs" / p.name)
        mask.save(ds / "masks" / p.name)
        added.append(p.stem)
    storage.mark_review(dataset, added)  # predictions: to verify in Annotation before training on them
    return {"added": len(added)}


# ---------------- 3D inference (nnU-Net) ----------------

@app.post("/api/inference3d/sessions")
def new_session3d():
    return {"id": nnunet_backend.new_session()}


@app.post("/api/inference3d/sessions/{sid}/files")
async def session3d_files(sid: str, files: List[UploadFile] = File(...), paths: List[str] = Form(...)):
    if len(paths) != len(files):
        raise HTTPException(400, "files/paths")
    for f, rel in zip(files, paths):
        _guard(nnunet_backend.stage_file, sid, rel, await f.read())
    return {"ok": True}


@app.post("/api/inference3d/sessions/{sid}/run")
def session3d_run(sid: str, model: str = Body(...), mirroring: bool = Body(False), again: bool = Body(False)):
    return _guard(nnunet_backend.run_session, sid, model, mirroring, again)


@app.get("/api/inference3d/sessions/{sid}")
def session3d_state(sid: str):
    return _guard(nnunet_backend.session_state, sid)


@app.get("/api/inference3d/sessions/{sid}/image/{item}")
def session3d_image(sid: str, item: str):
    d = _guard(nnunet_backend.session_dir, sid)
    return _volume_response(_guard(volumes.display_volume, d, item))


@app.get("/api/inference3d/sessions/{sid}/labels/{item}")
def session3d_labels(sid: str, item: str):
    d = _guard(nnunet_backend.session_dir, sid)
    return _volume_response(_guard(volumes.labels, d, item))


@app.get("/api/inference3d/sessions/{sid}/mesh/{item}")
def session3d_mesh(sid: str, item: str):
    d = _guard(nnunet_backend.session_dir, sid)
    return _guard(volumes.meshes, d, item)


@app.get("/api/inference3d/sessions/{sid}/thumb/{item}")
def session3d_thumb(sid: str, item: str, size: int = 128):
    d = _guard(nnunet_backend.session_dir, sid)
    return Response(_guard(volumes.thumbnail, d, item, size), media_type="image/png", headers=NO_CACHE)


@app.get("/api/inference3d/sessions/{sid}/zip")
def session3d_zip(sid: str):
    data = _guard(nnunet_backend.zip_session, sid)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="predictions3d_{sid}.zip"'})


@app.post("/api/inference3d/sessions/{sid}/to_dataset")
def session3d_to_dataset(sid: str, dataset: str = Body(..., embed=True)):
    """Predicted labels become annotations to correct in Annotation 3D."""
    _guard(storage.check_name, dataset)
    if storage.dataset_dir(dataset).exists():
        raise HTTPException(409, f"{dataset!r} is a 2D dataset")
    return {"added": _guard(nnunet_backend.session_to_dataset, sid, dataset)}


# ---------------- processing: tracking ----------------

class TrackConfig(BaseModel):
    source: str
    method: str = "hungarian"
    max_dist: float = Field(30.0, gt=0)
    max_gap: int = Field(0, ge=0, le=100)
    min_size: int = Field(10, ge=1)
    min_length: int = Field(2, ge=1)
    cls: int = Field(0, ge=0)
    sigma_acc: float = Field(2.0, gt=0)
    sigma_meas: float = Field(2.0, gt=0)


@app.get("/api/tracking/sources")
def tracking_sources():
    return tracking.list_sources()


@app.post("/api/tracking/run")
def tracking_run(cfg: TrackConfig):
    return _guard(tracking.run, cfg.source, cfg.method, cfg.max_dist, cfg.max_gap, cfg.min_size,
                  cfg.min_length, cfg.cls, cfg.sigma_acc, cfg.sigma_meas)


@app.get("/api/tracking/result")
def tracking_result(source: str):
    return _guard(tracking.result, source)


@app.get("/api/tracking/image/{t}")
def tracking_image(t: int, source: str):
    return Response(_guard(tracking.frame_image, source, t), media_type="image/png", headers=NO_CACHE)


@app.get("/api/tracking/overlay/{t}")
def tracking_overlay(t: int, source: str):
    return Response(_guard(tracking.overlay, source, t), media_type="image/png", headers=NO_CACHE)


class TrackEdit(BaseModel):
    source: str
    op: str
    t: int = 0
    i: int = 0
    t2: int = 0
    i2: int = 0


@app.get("/api/tracking/pick")
def tracking_pick(source: str, t: int, x: float, y: float):
    return _guard(tracking.pick, source, t, x, y)


@app.post("/api/tracking/edit")
def tracking_edit(e: TrackEdit):
    return _guard(tracking.edit, e.source, e.op, e.t, e.i, e.t2, e.i2)


@app.post("/api/tracking/undo")
def tracking_undo(source: str = Body(..., embed=True)):
    return _guard(tracking.undo, source)


@app.post("/api/tracking/save_labels")
def tracking_save_labels(source: str = Body(..., embed=True), dataset: str | None = Body(None, embed=True)):
    """The corrected tracks become the track labels of a dataset image."""
    if dataset and _guard(volumes.dataset_dir, dataset).exists():
        raise HTTPException(409, f"{dataset!r} is a 3D dataset")
    return _guard(tracking.save_labels, source, dataset)


@app.get("/api/tracking/csv")
def tracking_csv(source: str):
    data = _guard(tracking.to_csv, source)
    fname = "tracks_" + source.replace(":", "_") + ".csv"
    return Response(data, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{fname}"'})
