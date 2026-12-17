"""User settings, kept in data/settings.json."""
import json
import threading
from pathlib import Path

from . import storage

PATH = storage.ROOT / "settings.json"
DEFAULTS = {
    "theme": "dark",          # dark | light | system
    "framework": "pytorch",   # pytorch | tensorflow: used for new trainings
    "device": "auto",         # auto (GPU when usable) | cpu
    "threads": 0,             # CPU threads, 0 = framework default
    "network": "local",       # local (this computer only) | open (other computers too)
    "idle_stop": 120,         # s without any open page before the server stops (0 = never), see lifecycle.py
    "copy_dir": "",           # a folder the model is copied to at the end of each training ("" = none)
    "save_optimizer": True,   # PyTorch models keep their Adam state, for Continue (files about 3 times bigger)
}
CHOICES = {
    "theme": ("dark", "light", "system"),
    "framework": ("pytorch", "tensorflow"),
    "device": ("auto", "cpu"),
    "network": ("local", "open"),
}
_lock = threading.Lock()
_network = None  # cached: read on every request by the access check


def network() -> str:
    global _network
    if _network is None:
        _network = get()["network"]
    return _network


def get() -> dict:
    with _lock:
        try:
            data = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in data.items() if k in DEFAULTS})
    return out


def update(changes: dict) -> dict:
    cur = get()
    for k, v in changes.items():
        if k not in DEFAULTS:
            raise ValueError(f"Unknown setting: {k}")
        if k in CHOICES and v not in CHOICES[k]:
            raise ValueError(f"{k} must be one of {', '.join(CHOICES[k])}")
        if k == "threads" and (not isinstance(v, int) or not 0 <= v <= 256):
            raise ValueError("threads must be between 0 and 256")
        if k == "idle_stop" and (isinstance(v, bool) or not isinstance(v, int) or not (v == 0 or 60 <= v <= 86400)):
            raise ValueError("idle_stop must be 0 (never) or between 60 and 86400 s")
        if k == "save_optimizer" and not isinstance(v, bool):
            raise ValueError("save_optimizer must be true or false")
        if k == "copy_dir":
            if not isinstance(v, str):
                raise ValueError("copy_dir must be a folder path")
            v = v.strip().strip('"')
            if v:
                p = Path(v).expanduser()
                if not p.is_absolute():
                    raise ValueError("The copy folder must be a full path (C:\\… or /…)")
                if not p.is_dir():
                    raise ValueError(f"No such folder: {p}")
                v = str(p.resolve())
        cur[k] = v
    with _lock:
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        tmp.replace(PATH)
    global _network
    _network = cur["network"]
    return cur
