#!/usr/bin/env python3
"""Task Progress GUI: 로봇 작업 영상을 보고 진행도(0~100 %)와 성공 여부를 예측하는 로컬 VLM 도구.

  * 라벨 탭: LeRobot 데이터셋 에피소드마다 성공/실패와 최종 진행도를 표시 (meta/progress_labels.json)
  * 예측 탭: 로컬 비전-언어 모델(Qwen3.8 / Qwen3.5 / Gemma 4 ...)로 제로샷 또는 LoRA 어댑터로 예측, 정답과 비교
  * 학습 탭: 라벨로 LoRA 파인튜닝 (RTX PRO 6000 96 GB 한 장 기준)

Run:   bash scripts/run_gui.sh            -> http://127.0.0.1:7900/
The server binds 127.0.0.1 only, uses the Python standard library only and makes no network requests.
GPU work (prediction, training) runs as a subprocess with this repository's .venv python, one job at a time.
"""
from __future__ import annotations

import os

for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_name] = "1"

import argparse
import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import core  # noqa: E402

ROOT = PKG.parent
WORKERS = PKG / "workers"
DEFAULT_PORT = 7900
LOCK = threading.RLock()
PROCS: dict[str, subprocess.Popen] = {}
APP = {"ds": None, "port": 0, "runs": ROOT / "runs", "models_dirs": [ROOT / "models"], "demo": False}
PREFERRED_MODELS = ("Qwen3.8-27B", "Qwen3.5-9B", "gemma-4-31B-it", "Qwen3-VL-8B-Instruct")


# ------------------------------------------------------------------------------------------------ helpers
def slug(s, fallback="job"):
    s = re.sub(r"[^0-9A-Za-z가-힣._-]+", "_", (s or "").strip()).strip("_.")[:48]
    return s or fallback


def jobs_dir():
    return APP["runs"] / "jobs"


def adapters_dir():
    return APP["runs"] / "adapters"


def find_models():
    """{name: path} of local model folders (a folder with config.json, not a LoRA adapter)."""
    out = {}
    for base in APP["models_dirs"]:
        base = Path(base)
        if (base / "config.json").is_file():
            out[base.name] = str(base)
            continue
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if (d / "config.json").is_file() and not (d / "adapter_config.json").is_file():
                    out[d.name] = str(d)
    if APP["demo"]:
        out["fake (demo)"] = "fake"
    pref = [n for n in PREFERRED_MODELS if n in out]
    return {n: out[n] for n in pref + [n for n in out if n not in pref]}


def find_adapters():
    out = []
    base = adapters_dir()
    if base.is_dir():
        for d in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "adapter_config.json").is_file() and not d.name.endswith(".partial"):
                cfg = core.read_json(d / "train_config.json", {})
                out.append({"name": d.name, "path": str(d), "base_model": cfg.get("base_model", ""),
                            "frames": cfg.get("frames"), "side": cfg.get("side"), "steps": cfg.get("steps"),
                            "stopped": cfg.get("stopped", False), "dataset": cfg.get("dataset", ""),
                            "optimizer_steps": cfg.get("optimizer_steps")})
    return out


def gpu_info():
    if not shutil.which("nvidia-smi"):
        return "GPU 없음"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return out[0] if out else "GPU 없음"
    except (OSError, subprocess.SubprocessError):
        return "GPU 확인 실패"


def settings(ds):
    return ds.labels.setdefault("settings", {"task": "", "steps": [], "cam": ""})


# ------------------------------------------------------------------------------------------------ jobs
def running_job():
    for jid, p in PROCS.items():
        if p.poll() is None:
            st = core.read_json(jobs_dir() / jid / "status.json", {})
            if st.get("state") in ("done", "stopped", "failed"):  # worker is only exiting: give it a moment
                try:
                    p.wait(10)
                    continue
                except subprocess.TimeoutExpired:
                    pass
            return jid
    return None


def job_info(d: Path):
    job = core.read_json(d / "job.json", {})
    st = core.read_json(d / "status.json", {})
    proc = PROCS.get(d.name)
    state = st.get("state", "starting")
    if proc is not None and proc.poll() is not None and state in ("starting", "loading", "running"):
        state = "failed" if proc.returncode else "done"
    elif proc is None and state in ("starting", "loading", "running"):
        state = "failed"  # the GUI was restarted while it ran: the worker is gone
    return {"id": d.name, "kind": job.get("kind"), "name": job.get("name", d.name), "state": state,
            "created": job.get("created"), "dataset": job.get("dataset"), "model": job.get("model_name"),
            "adapter": job.get("adapter_name", ""), "done": st.get("done", st.get("step", 0)),
            "total": st.get("total", len(job.get("episodes", []))), "loss": st.get("loss"), "eta": st.get("eta"),
            "episodes": len(job.get("episodes", [])), "mode": job.get("mode")}


def list_jobs():
    base = jobs_dir()
    if not base.is_dir():
        return []
    return [job_info(d) for d in sorted(base.iterdir(), reverse=True) if (d / "job.json").is_file()]


def start_job(kind, job):
    if running_job():
        raise ValueError("다른 GPU 작업이 실행 중입니다. 끝나거나 중지한 뒤에 시작하세요.")
    stem = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}-" + slug(job.get("name"), kind)
    jid, k = stem, 1
    while (jobs_dir() / jid).exists():
        k += 1
        jid = f"{stem}-{k}"
    d = jobs_dir() / jid
    d.mkdir(parents=True)
    job.update(kind=kind, created=time.time())
    core.write_json_atomic(d / "job.json", job)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    script = WORKERS / ("train.py" if kind == "train" else "predict.py")
    with (d / "log.txt").open("w", encoding="utf-8") as logf:
        PROCS[jid] = subprocess.Popen([sys.executable, str(script), str(d)], cwd=str(ROOT), stdout=logf,
                                      stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return jid


def stop_job(jid):
    proc = PROCS.get(jid)
    if proc is None or proc.poll() is not None:
        return

    def kill():
        # SIGINT: the worker finishes its current step (training saves the adapter); then SIGTERM, SIGKILL.
        for sig, wait in ((signal.SIGINT, 120), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
            if proc.poll() is not None:
                return
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(wait)
            except subprocess.TimeoutExpired:
                continue
    threading.Thread(target=kill, daemon=True).start()


def read_predictions(d: Path):
    out = []
    path = d / "predictions.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def job_detail(jid):
    d = jobs_dir() / slug(jid)
    if not (d / "job.json").is_file():
        raise KeyError("작업을 찾지 못했습니다.")
    info = job_info(d)
    job = core.read_json(d / "job.json", {})
    log = (d / "log.txt").read_text(encoding="utf-8", errors="replace") if (d / "log.txt").is_file() else ""
    info["log"] = "\n".join(log.splitlines()[-300:])
    info["job"] = {k: v for k, v in job.items() if k not in ("episodes", "train_eps", "val_eps")}
    if job.get("kind") == "train":
        info["metrics"] = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()] \
            if (d / "metrics.jsonl").is_file() else []
        info["adapter"] = core.read_json(d / "status.json", {}).get("adapter")
    else:
        info["evaluation"] = evaluate(job, read_predictions(d))
    return info


def evaluate(job, preds):
    """Metrics of a prediction job against the CURRENT labels (so fixing a label updates the numbers)."""
    ds = APP["ds"]
    if ds is None or not preds or str(ds.root) != str(Path(job.get("dataset", "")).resolve()):
        return {"rows": [], "summary": None}
    rows = []
    for p in preds:
        ep = int(p["ep"])
        if ep not in ds.episodes:
            continue
        m = core.episode_metrics(p, ds.target(ep))
        rows.append({"ep": ep, "split": ds.split(ep), "pred_final": round(p["progress"][-1], 1),
                     "pred_success": p.get("success"), "seconds": p.get("seconds"),
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}})
    groups = {"all": rows, "val": [r for r in rows if r["split"] == "val"], "train": [r for r in rows if r["split"] == "train"]}
    return {"rows": rows, "summary": {k: core.summarize(v) for k, v in groups.items() if v}}


def episode_predictions(ep):
    ds = APP["ds"]
    out = []
    base = jobs_dir()
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir(), reverse=True):
        job = core.read_json(d / "job.json", {})
        if job.get("kind") != "predict" or str(Path(job.get("dataset", "")).resolve()) != str(ds.root):
            continue
        for p in read_predictions(d):
            if int(p["ep"]) == ep:
                label = job.get("model_name", "?") + (f" + {job['adapter_name']}" if job.get("adapter_name") else "")
                out.append({"job": d.name, "label": f"{label} · {job.get('mode', 'full')} · {d.name[:15]}",
                            "times": p["times"], "progress": p["progress"], "success": p.get("success"),
                            "raw": p.get("raw", ""), "metrics": core.episode_metrics(p, ds.target(ep))})
        if len(out) >= 12:
            break
    return out


def episode_detail(ep):
    ds = APP["ds"]
    cams = {}
    for cam in ds.cams:
        _, offset, duration = ds.video(ep, cam)
        cams[cam] = {"url": f"/video?ep={ep}&cam={cam}", "offset": offset, "duration": duration}
    tgt = ds.target(ep)
    dur = ds.duration(ep)
    grid = [round(dur * i / 100, 3) for i in range(101)]
    truth = None
    if tgt is not None and tgt.get("final") is not None:
        truth = {"times": grid, "progress": [core.progress_at(t, tgt) for t in grid]}
    return {"ep": ep, "cams": cams, "duration": dur, "task": ds.task(ep), "label": ds.label(ep),
            "split": ds.split(ep), "subtasks": ds.subtasks().get(ep, []), "truth": truth,
            "predictions": episode_predictions(ep)}


def pick_episodes(ds, which, ep=None):
    if which == "this":
        return [int(ep)]
    if which == "val":
        return [e for e in sorted(ds.episodes) if ds.split(e) == "val"]
    if which == "labeled_val":
        return [e for e in sorted(ds.episodes) if ds.split(e) == "val" and ds.target(e) is not None]
    if which == "all":
        return sorted(ds.episodes)
    if isinstance(which, list):
        return [int(e) for e in which if int(e) in ds.episodes]
    raise ValueError("에피소드 선택이 잘못되었습니다.")


def resolve_model(name):
    models = find_models()
    if name not in models:
        raise ValueError(f"모델을 찾지 못했습니다: {name}. models/ 폴더에 모델을 넣으세요 (매뉴얼 3장).")
    return models[name]


def start_predict(req):
    ds = APP["ds"]
    st = settings(ds)
    adapter = None
    if req.get("adapter"):
        adapter = next((a for a in find_adapters() if a["name"] == req["adapter"]), None)
        if adapter is None:
            raise ValueError("어댑터를 찾지 못했습니다.")
    if adapter and not req.get("model"):
        model_path, model_name = adapter["base_model"], Path(adapter["base_model"]).name
    else:
        model_name = req.get("model") or ""
        model_path = resolve_model(model_name)
    eps = pick_episodes(ds, req.get("episodes", "this"), req.get("ep"))
    if not eps:
        raise ValueError("예측할 에피소드가 없습니다 (검증 세트가 비었으면 라벨 탭에서 검증 비율을 확인하세요).")
    frames = int(req.get("frames") or (adapter or {}).get("frames") or 12)
    side = int(req.get("side") or (adapter or {}).get("side") or 448)
    if not 2 <= frames <= 64:
        raise ValueError("프레임 수는 2~64 사이여야 합니다.")
    steps = (adapter or {}).get("steps") if adapter else (st.get("steps") or None)
    job = {"name": f"{model_name}{'+' + adapter['name'] if adapter else ''}", "dataset": str(ds.root),
           "cam": req.get("cam") or st.get("cam") or ds.default_cam, "episodes": eps, "model": model_path,
           "model_name": model_name, "adapter": adapter["path"] if adapter else "",
           "adapter_name": adapter["name"] if adapter else "", "frames": frames, "side": side,
           "mode": req.get("mode", "full"), "points": int(req.get("points", 8)), "task": st.get("task", ""),
           "steps": steps, "load_4bit": bool(req.get("load_4bit")), "max_new_tokens": 64 + 6 * frames}
    return start_job("predict", job)


def start_train(req):
    ds = APP["ds"]
    st = settings(ds)
    model_name = req.get("model") or ""
    model_path = resolve_model(model_name)
    name = slug(req.get("name") or f"{model_name}-{ds.root.name}", "adapter")
    if (adapters_dir() / name).exists() and not req.get("overwrite"):
        raise ValueError(f"같은 이름의 어댑터가 이미 있습니다: {name}. 이름을 바꾸거나 '덮어쓰기'를 켜세요.")
    train_eps = [e for e in sorted(ds.episodes) if ds.split(e) == "train" and ds.target(e) is not None]
    val_eps = [e for e in sorted(ds.episodes) if ds.split(e) == "val" and ds.target(e) is not None]
    usable = [e for e in train_eps if ds.target(e).get("final") is not None and ds.target(e).get("success") is not None]
    if not usable:
        raise ValueError("학습 세트에 성공/실패와 최종 진행도가 모두 있는 에피소드가 없습니다. 라벨 탭에서 먼저 표시하세요.")
    job = {"name": name, "dataset": str(ds.root), "cam": req.get("cam") or st.get("cam") or ds.default_cam,
           "model": model_path, "model_name": model_name, "out": str(adapters_dir() / name),
           "train_eps": train_eps, "val_eps": val_eps, "episodes": train_eps,
           "frames": int(req.get("frames", 8)), "side": int(req.get("side", 448)),
           "epochs": int(req.get("epochs", 3)), "windows": int(req.get("windows", 4)),
           "lr": float(req.get("lr", 1e-4)), "r": int(req.get("r", 16)), "alpha": int(req.get("alpha", 32)),
           "dropout": float(req.get("dropout", 0.05)), "grad_accum": int(req.get("grad_accum", 8)),
           "load_4bit": bool(req.get("load_4bit")), "grad_ckpt": bool(req.get("grad_ckpt", True)),
           "steps": st.get("steps") or None, "task": st.get("task", ""), "seed": int(req.get("seed", 0)),
           "val_every": int(req.get("val_every", 25))}
    if not 2 <= job["frames"] <= 32:
        raise ValueError("학습 프레임 수는 2~32 사이여야 합니다.")
    return start_job("train", job)


# ------------------------------------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, body: bytes, ctype: str, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False, allow_nan=False, default=str).encode(), "application/json", status)

    def host_ok(self):
        # Blocks DNS rebinding: only requests addressed to this machine's loopback are served.
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send((PKG / "page.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                ds = APP["ds"]
                return self.reply({"dataset": ds.summary() if ds else None, "settings": settings(ds) if ds else None,
                                   "models": list(find_models()), "adapters": find_adapters(), "jobs": list_jobs(),
                                   "running": running_job(), "gpu": gpu_info(), "port": APP["port"],
                                   "runs": str(APP["runs"])})
            if url.path == "/api/jobs":
                return self.reply({"jobs": list_jobs(), "running": running_job()})
            if url.path == "/api/job":
                return self.reply(job_detail(q["id"]))
            if APP["ds"] is None:
                raise ValueError("데이터셋을 먼저 불러오세요.")
            if url.path == "/api/episode":
                return self.reply(episode_detail(int(q["ep"])))
            if url.path == "/video":
                return self.send_video(APP["ds"].video(int(q["ep"]), q["cam"])[0])
            self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self):
        if not self.host_ok() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply({"error": "Forbidden"}, 403)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            with LOCK:
                if path == "/api/load":
                    APP["ds"] = core.Dataset(req["path"])
                    return self.reply(APP["ds"].summary())
                if path == "/api/stop":
                    stop_job(req["id"])
                    return self.reply({"ok": True})
                if path == "/api/delete_job":
                    jid = slug(req["id"])
                    if PROCS.get(jid) is not None and PROCS[jid].poll() is None:
                        raise ValueError("실행 중인 작업은 지울 수 없습니다. 먼저 중지하세요.")
                    shutil.rmtree(jobs_dir() / jid, ignore_errors=True)
                    PROCS.pop(jid, None)
                    return self.reply({"ok": True})
                ds = APP["ds"]
                if ds is None:
                    raise ValueError("데이터셋을 먼저 불러오세요.")
                if path == "/api/label":
                    kw = {k: req[k] for k in ("success", "final_progress", "note") if k in req}
                    ds.set_label(int(req["ep"]), **kw)
                    return self.reply({"label": ds.label(int(req["ep"]))})
                if path == "/api/label_bulk":
                    eps = pick_episodes(ds, req.get("episodes", "all"))
                    only_unlabeled = bool(req.get("only_unlabeled", True))
                    n = 0
                    for e in eps:
                        if only_unlabeled and ds.label(e).get("success") is not None:
                            continue
                        kw = {k: req[k] for k in ("success", "final_progress") if k in req}
                        ds.set_label(e, **kw)
                        n += 1
                    return self.reply({"changed": n})
                if path == "/api/import_success":
                    found = ds.success_from_data()
                    if not found:
                        raise ValueError("데이터에 성공 여부 컬럼이 없습니다 (찾은 이름: " + ", ".join(core.SUCCESS_KEYS) + ").")
                    for e, s in found.items():
                        ds.set_label(e, success=s)
                    return self.reply({"changed": len(found), "key": ds.success_key})
                if path == "/api/split":
                    ds.set_split(req.get("val_frac"), req.get("seed"))
                    return self.reply(ds.summary())
                if path == "/api/settings":
                    st = settings(ds)
                    if "task" in req:
                        st["task"] = str(req["task"] or "").strip()
                    if "steps" in req:
                        steps = req["steps"]
                        if isinstance(steps, str):
                            steps = [s.strip() for s in re.split(r"[\n,]+", steps)]
                        st["steps"] = [s for s in steps if s]
                    if "cam" in req:
                        if req["cam"] and req["cam"] not in ds.cams:
                            raise ValueError("알 수 없는 카메라입니다.")
                        st["cam"] = req["cam"] or ""
                    ds.save_labels()
                    return self.reply(st)
                if path == "/api/predict":
                    return self.reply({"id": start_predict(req)})
                if path == "/api/train":
                    return self.reply({"id": start_train(req)})
            self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def send_video(self, path: Path):
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if m:
            a, b = m.groups()
            if a:
                start, end = int(a), min(int(b), size - 1) if b else size - 1
            elif b:
                start = max(0, size - int(b))
            status = 206
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)  # nohup/& would otherwise inherit SIG_IGN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="LeRobot 데이터셋 폴더 (화면에서도 입력 가능)")
    ap.add_argument("--models", action="append", default=[], help="모델 폴더(들)가 있는 곳 (기본 ./models, 여러 번 가능)")
    ap.add_argument("--runs", help="작업 기록·어댑터 저장 위치 (기본 ./runs)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--demo", action="store_true", help="GPU 없이 화면을 시험하는 가짜 모델을 목록에 추가")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        import selftest
        return selftest.run()
    APP["models_dirs"] = [Path(p).expanduser().resolve() for p in args.models] + [ROOT / "models"]
    if args.runs:
        APP["runs"] = Path(args.runs).expanduser().resolve()
    APP["demo"] = args.demo
    if args.dataset:
        APP["ds"] = core.Dataset(args.dataset)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    APP["port"] = server.server_address[1]
    url = f"http://127.0.0.1:{APP['port']}/"
    print(f"Task Progress GUI: {url}  (loopback only, offline)  models: {', '.join(find_models()) or 'none in ./models'}")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for jid in list(PROCS):
            stop_job(jid)


if __name__ == "__main__":
    main()
