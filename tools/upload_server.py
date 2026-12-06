"""Receives recordings from the iPhone app over Wi-Fi and processes them immediately.

    .venv/bin/python tools/upload_server.py            (the dashboard starts it automatically)

  GET  /ping                     -> {"ok": true, "host": ...}          the app shows "Mac connected"
  POST /upload?name=<folder>     body = zip of the recording folder   -> imported into data/runs/<folder>
  GET  /jobs                     -> import / processing status of every upload
The service is advertised with Bonjour as _visilam._tcp so the app finds the Mac without an IP address.
"""
from __future__ import annotations

import json
import shutil
import socket
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slam.dataset import DATA  # noqa: E402

PORT = 8502
RUNS = DATA / "runs"
INBOX = DATA / "inbox"
JOBS_FILE = DATA / "inbox" / "jobs.json"
app = FastAPI()
lock = threading.Lock()


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def jobs():
    try:
        return json.loads(JOBS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def set_job(name, **kw):
    with lock:
        j = jobs()
        j.setdefault(name, {}).update(kw, updated=time.strftime("%H:%M:%S"))
        JOBS_FILE.write_text(json.dumps(j, indent=1))


def safe_name(name: str) -> str:
    keep = "".join(c for c in name if c.isalnum() or c in "-_.")
    return keep.strip(".") or f"upload_{int(time.time())}"


def process(name: str, zpath: Path):
    try:
        set_job(name, status="extracting")
        tmp = INBOX / f"_{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():                       # refuse paths that escape the folder
                if m.startswith("/") or ".." in Path(m).parts:
                    raise ValueError(f"bad path in zip: {m}")
            z.extractall(tmp)
        cand = [p.parent for p in tmp.rglob("frames.csv")]
        if not cand:
            raise ValueError("zip has no frames.csv")
        dest = RUNS / name
        if dest.exists():
            dest = RUNS / f"{name}_{int(time.time())}"
        shutil.move(str(cand[0]), str(dest))
        shutil.rmtree(tmp, ignore_errors=True)
        zpath.unlink(missing_ok=True)
        from slam.dataset import run_problem
        bad = run_problem(dest)
        if bad:
            set_job(name, status=f"error: recording unusable ({bad})", folder=dest.name)
            return
        set_job(name, status="imported", folder=dest.name)
        mf = dest / "manifest.json"
        experiment = json.loads(mf.read_text()).get("experiment") if mf.exists() else ""
        if experiment == "calib":
            set_job(name, status="imported (calibration run: calibrate it in the dashboard)")
            return
        set_job(name, status="processing")
        from slam.pipeline import run
        modes = ("arkit", "imu_only", "vo_mono", "vo_lidar", "vio", "slam", "slam_pg")
        out = run(dest, modes, progress=lambda f, m: set_job(name, status=f"processing {f * 100:.0f}%", step=m))
        t = out["table"]
        best = t.loc[t["mode"] == "slam_pg", "ate_rmse_m"]
        set_job(name, status="done", ate_slam_pg=float(best.iloc[0]) if len(best) else None)
    except Exception as e:
        traceback.print_exc()
        set_job(name, status=f"error: {e}")


@app.get("/ping")
def ping():
    return {"ok": True, "host": socket.gethostname(), "runs": len(list(RUNS.glob("*")))}


@app.get("/jobs")
def get_jobs():
    return jobs()


@app.post("/upload")
async def upload(request: Request, name: str):
    name = safe_name(name)
    INBOX.mkdir(parents=True, exist_ok=True)
    zpath = INBOX / f"{name}.zip"
    set_job(name, status="receiving", bytes=0)
    n = 0
    with open(zpath, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            n += len(chunk)
    set_job(name, status="received", bytes=n)
    threading.Thread(target=process, args=(name, zpath), daemon=True).start()
    return JSONResponse({"ok": True, "name": name, "bytes": n})


def advertise():
    """Bonjour advertisement that follows Wi-Fi changes (re-registers when the Mac's IP changes)."""
    def loop():
        from zeroconf import ServiceInfo, Zeroconf
        host = socket.gethostname().split(".")[0]
        zc, info, cur = None, None, None
        while True:
            ip = local_ip()
            if ip != cur:
                try:
                    if zc is not None:
                        zc.unregister_all_services()
                        zc.close()
                    info = ServiceInfo("_visilam._tcp.local.", f"VI-SLAM on {host}._visilam._tcp.local.",
                                       addresses=[socket.inet_aton(ip)], port=PORT, properties={"path": "/upload"},
                                       server=f"{host}-visilam.local.")
                    zc = Zeroconf()
                    zc.register_service(info)
                    cur = ip
                    print(f"Bonjour: advertising _visilam._tcp at {ip}:{PORT}", flush=True)
                except Exception as e:
                    print(f"Bonjour error ({e}); enter http://{ip}:{PORT} in the app", flush=True)
                    cur = ip
            time.sleep(10)

    threading.Thread(target=loop, daemon=True).start()


if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    INBOX.mkdir(parents=True, exist_ok=True)
    zc = advertise()
    print(f"upload server: http://{local_ip()}:{PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
