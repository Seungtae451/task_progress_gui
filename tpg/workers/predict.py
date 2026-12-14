"""Predict task progress + success for a list of episodes. Run by the GUI:  python predict.py <job_dir>

job.json: dataset, cam, episodes, model (folder, or "fake" for the self test), adapter (LoRA folder or ""),
frames, side, mode ("full": one call per episode -> a progress value for every sampled frame;
"online": `points` calls per episode, each seeing only the frames up to that moment, like a live monitor),
points, task (override, "" = the dataset's task text), steps (optional step names), load_4bit, max_new_tokens.
Writes predictions.jsonl (one line per episode) and status.json.
"""
from __future__ import annotations

import json
import time
import traceback

from common import STOP, gpu_line, log, setup, status

import core


def fake_answer(times, duration):
    """Deterministic stand-in for a model (self test): progress follows time, success near the end."""
    prog = [min(100.0, 100.0 * t / max(duration, 1e-6) + 3.0) for t in times]
    return json.dumps({"progress": [round(p) for p in prog], "success": times[-1] / duration > 0.9})


def main():
    job_dir, job = setup()
    ds = core.Dataset(job["dataset"])
    cam = job.get("cam") or ds.default_cam
    eps = [int(e) for e in job["episodes"]]
    n, side, mode = int(job.get("frames", 12)), int(job.get("side", 448)), job.get("mode", "full")
    points = max(2, int(job.get("points", 8)))
    steps = job.get("steps") or None
    fake = job.get("model") == "fake"
    status(job_dir, state="loading", done=0, total=len(eps))
    log(f"{len(eps)} episode(s), camera {cam}, {n} frames/call, mode {mode}")
    if fake:
        model = processor = None
        log("model: fake (self test)")
    else:
        import vlm
        log(gpu_line())
        t0 = time.time()
        log(f"loading model {job['model']}" + (f" + LoRA {job['adapter']}" if job.get("adapter") else ""))
        model, processor = vlm.load(job["model"], job.get("adapter") or None, bool(job.get("load_4bit")))
        log(f"model loaded in {time.time() - t0:.0f}s")
    out_path = job_dir / "predictions.jsonl"
    failed = []
    status(job_dir, state="running")
    for k, ep in enumerate(eps):
        if STOP["flag"]:
            log("stopped")
            break
        t0 = time.time()
        try:
            video, offset, dur = ds.video(ep, cam)
            task = job.get("task") or ds.task(ep)
            if mode == "online":
                curve_t, curve_p, succ, raws = [], [], None, []
                ends = [dur * (i + 1) / points for i in range(points)]
                for end in ends:
                    if STOP["flag"]:
                        break
                    times = core.frame_times(dur, n, end, ds.fps)
                    raw, prog, s = ask(model, processor, ds, video, offset, dur, task, times, side, steps, job, fake)
                    curve_t.append(times[-1])
                    curve_p.append(prog[-1])
                    succ = s
                    raws.append(raw)
                rec = {"times": curve_t, "progress": curve_p, "success": succ, "raw": raws[-1] if raws else ""}
            else:
                times = core.frame_times(dur, n, None, ds.fps)
                raw, prog, succ = ask(model, processor, ds, video, offset, dur, task, times, side, steps, job, fake)
                rec = {"times": times, "progress": prog, "success": succ, "raw": raw}
            rec.update(ep=ep, task=task, duration=dur, seconds=round(time.time() - t0, 1), mode=mode)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"[{k + 1}/{len(eps)}] episode {ep}: final progress {rec['progress'][-1]:.0f}%, "
                f"success {rec['success']}  ({rec['seconds']}s)")
        except Exception as exc:  # one bad episode must not end a long batch
            failed.append(ep)
            log(f"[{k + 1}/{len(eps)}] episode {ep} FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        status(job_dir, done=k + 1, failed=failed)
    status(job_dir, state="stopped" if STOP["flag"] else "done", failed=failed)
    log("done")


def ask(model, processor, ds, video, offset, dur, task, times, side, steps, job, fake):
    if fake:
        raw = fake_answer(times, dur)
    else:
        import vlm
        frames = core.sample_frames(video, offset, dur, times, side)
        raw = vlm.generate(model, processor, core.messages(task, frames, steps), int(job.get("max_new_tokens", 256)))
    prog, succ = core.parse_answer(raw, len(times))
    return raw, prog, succ


if __name__ == "__main__":
    main()
