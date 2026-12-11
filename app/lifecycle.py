"""Stops the server once no page of the application has been open for a while,
so that closing the browser does not leave it running unseen.

Each open page says it is there (POST /api/alive) every 15 s. A watcher checks
every 5 s: when no page has said so for Settings > "Stop when closed" seconds
(idle_stop, 0 = never), the process ends, as with the Quit button.

- It never stops while there is work: a training (U-Net, TensorFlow or
  nnU-Net) or 3D predictions waiting or running. The delay then counts from
  the end of that work, so a training left to run with the browser closed
  ends on its own, then the server stops.
- Nothing stops before a first page has been seen: a server whose browser
  did not open stays up.
- Only the server started by launch.py (the Desktop icon) watches; one started
  by hand (uvicorn, launch.py --console) never stops on its own.
"""
import os
import threading
import time

from . import settings

ENV = "MODELS_CREATOR_IDLE_STOP"  # "1": set by launch.py for the server it starts
CHECK = 5  # s between two checks

_state = {"seen": None, "thread": None}


def alive():
    """A page is open."""
    _state["seen"] = time.monotonic()


def busy() -> bool:
    from . import nnunet_backend
    from .training import trainer
    return trainer.snapshot().get("state") in ("starting", "running") or nnunet_backend.busy()


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _watch():
    while True:
        time.sleep(CHECK)
        if _state["seen"] is None:
            continue  # no page yet
        if busy():
            _state["seen"] = time.monotonic()  # the delay counts from the end of the work
            continue
        delay = settings.get()["idle_stop"]
        if delay and time.monotonic() - _state["seen"] > delay:
            print(f"No page open for {delay} s: the server stops.", flush=True)
            os._exit(0)


def start():
    """Starts the watcher, once, if this server was started by launch.py."""
    if enabled() and _state["thread"] is None:
        _state["thread"] = threading.Thread(target=_watch, daemon=True, name="idle-stop")
        _state["thread"].start()
