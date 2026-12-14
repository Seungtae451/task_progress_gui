"""Helpers every GPU worker shares: read job.json, report progress to status.json, stop cleanly on SIGINT/SIGTERM."""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_name] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

STOP = {"flag": False}


def _stop(signum, frame):
    if STOP["flag"]:  # second signal: give up now
        raise KeyboardInterrupt
    STOP["flag"] = True
    print("stop requested: finishing the current step", flush=True)


def setup():
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    job_dir = Path(sys.argv[1]).resolve()
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    return job_dir, job


def status(job_dir, **kw):
    path = Path(job_dir) / "status.json"
    try:
        cur = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cur = {}
    cur.update(kw, updated=time.time())
    tmp = path.with_name(".status.json.tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def log(msg):
    print(msg, flush=True)


def gpu_line():
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return f"GPU: {p.name}, {p.total_memory / 2**30:.0f} GB, torch {torch.__version__}"
        return f"GPU: none (CPU only, very slow), torch {torch.__version__}"
    except ImportError:
        return "GPU: torch is not installed (bash scripts/setup.sh installs it when an NVIDIA GPU is present)"
