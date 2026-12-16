"""Score a U-Net tracking model against the true track labels.

Predicts the images of a folder (imgs/*.tif, with masks/*.tif as the track
labels) through the running app, then tracks the predicted masks with U-Net,
Hungarian and Kalman. A true disk counts as found when one track covers all
its dates and stays on it.

    python data_examples/score_tracking.py MODEL [FOLDER] [APP_URL]

FOLDER defaults to data_examples/tests/traces_9ch_test, APP_URL to
http://127.0.0.1:8765. See docs/unet_tracking_tests.md."""
import json, sys, urllib.request, uuid
from pathlib import Path
import tifffile

model = sys.argv[1]
T = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data_examples/tests/traces_9ch_test")
B = sys.argv[3].rstrip("/") if len(sys.argv) > 3 else "http://127.0.0.1:8765"


def post_multipart(url, fields, files):
    bnd = uuid.uuid4().hex
    body = b""
    for k, v in fields:
        body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, name, data in files:
        body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n"
    body += f"--{bnd}--\r\n".encode()
    r = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={bnd}"})
    try:
        return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e:
        return {"error": e.code, "detail": e.read().decode()}


def post_json(url, obj):
    r = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))


def score(res, lab):
    good = 0
    for tr in res["tracks"]:
        ids = {int(lab[p["t"], int(round(p["y"])), int(round(p["x"]))]) for p in tr["points"]}
        if tr["n"] == lab.shape[0] and len(ids) == 1 and 0 not in ids:
            good += 1
    return good


sid = json.load(urllib.request.urlopen(urllib.request.Request(B + "/api/inference/sessions", method="POST")))["id"]
imgs = sorted((T / "imgs").glob("*.tif"))
res = post_multipart(f"{B}/api/inference/sessions/{sid}/predict", [("model", model), ("threshold", "0.5")],
                     [("files", p.name, p.read_bytes()) for p in imgs])
if isinstance(res, dict):
    print(res); sys.exit(1)
print("session", sid)
tot = {"unet": 0, "hungarian": 0, "kalman": 0}
n_gt = 0
for r in res:
    lab = tifffile.imread(T / "masks" / f"{r['name']}.tif")
    n_gt += int(lab.max())
    line = f"{r['name']}: {int(lab.max())} disks"
    for m in tot:
        tr = post_json(B + "/api/tracking/run", {"source": r["source"], "method": m, "max_dist": 30, "max_gap": 0,
                                                 "min_size": 10, "min_length": 2})
        g = score(tr, lab)
        tot[m] += g
        line += f" · {m} {g}/{len(tr['tracks'])}"
    print(line)
print("disks found whole (one track, 9 dates):", {k: f"{v}/{n_gt}" for k, v in tot.items()})
# the result shown in Processing is the unet one
post_json(B + "/api/tracking/run", {"source": res[0]["source"], "method": "unet", "max_dist": 30, "min_size": 10, "min_length": 2})
