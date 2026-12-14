"""LoRA fine-tuning of a local vision-language model on this dataset's progress/success labels.
Run by the GUI:  python train.py <job_dir>

Every training example is one window of an episode: N frames from its start up to a random moment (or the whole
episode), and the answer the model should give, e.g. {"progress":[0,8,21,...,64],"success":false}. The loss covers
only the answer tokens, so the model learns exactly the reply format the predictor parses.

job.json: dataset, cam, model, out (adapter folder), train_eps, val_eps, frames, side, epochs, windows, lr, r, alpha,
dropout, grad_accum, load_4bit, steps, task, seed, val_every, grad_ckpt.
Writes metrics.jsonl (loss per optimizer step, val loss) and status.json; the adapter goes to <out>.partial and is
renamed to <out> when training ends (also when stopped early: then train_config.json says "stopped": true).
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
import traceback
from pathlib import Path

from common import STOP, gpu_line, log, setup, status

import core


def windows_for(ds, eps, job, rng):
    out = []
    for ep in eps:
        tgt = ds.target(ep)
        if tgt is None:
            continue
        for w in core.training_windows(tgt, int(job["frames"]), int(job["windows"]), rng, ds.fps):
            if w["progress"] is None or w["success"] is None:
                continue
            out.append({"ep": ep, **w})
    return out


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    x = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, x)))


def main():
    job_dir, job = setup()
    ds = core.Dataset(job["dataset"])
    cam = job.get("cam") or ds.default_cam
    rng = random.Random(int(job.get("seed", 0)))
    fake = job.get("model") == "fake"
    out = Path(job["out"]).resolve()
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    epochs, accum = int(job.get("epochs", 2)), max(1, int(job.get("grad_accum", 8)))
    steps_list = job.get("steps") or None

    train_eps, val_eps = [int(e) for e in job["train_eps"]], [int(e) for e in job["val_eps"]]
    per_epoch = len(windows_for(ds, train_eps, job, random.Random(0)))
    if per_epoch == 0:
        raise SystemExit("학습에 쓸 라벨된 에피소드가 없습니다 (성공/실패와 최종 진행도를 먼저 표시하세요).")
    total_steps = max(1, math.ceil(per_epoch * epochs / accum))
    val = windows_for(ds, val_eps, {**job, "windows": 1}, random.Random(1))[:int(job.get("val_max", 24))]
    log(f"train: {len(train_eps)} episodes -> {per_epoch} windows/epoch x {epochs} epochs, "
        f"{total_steps} optimizer steps (grad_accum {accum}); val: {len(val)} windows")
    status(job_dir, state="loading", step=0, total=total_steps, epoch=0)
    metrics = job_dir / "metrics.jsonl"

    def record(**kw):
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    def example(w):
        video, offset, dur = ds.video(w["ep"], cam)
        task = job.get("task") or ds.task(w["ep"])
        frames = core.sample_frames(video, offset, dur, w["times"], int(job.get("side", 448)))
        ans = core.answer_json(w["progress"], w["success"])
        return vlm.train_example(processor, core.messages(task, frames, steps_list),
                                 core.messages(task, frames, steps_list, ans))

    if fake:
        model = processor = vlm = None
        log("model: fake (self test)")
    else:
        import torch
        import vlm
        from peft import LoraConfig, get_peft_model
        log(gpu_line())
        t0 = time.time()
        model, processor = vlm.load(job["model"], None, bool(job.get("load_4bit")), train=True)
        if job.get("load_4bit"):
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(job.get("grad_ckpt", True)))
        elif job.get("grad_ckpt", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        targets = vlm.lora_targets(model)
        cfg = LoraConfig(r=int(job.get("r", 16)), lora_alpha=int(job.get("alpha", 32)),
                         lora_dropout=float(job.get("dropout", 0.05)), target_modules=targets, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"model loaded in {time.time() - t0:.0f}s; LoRA on {len(targets)} layers, {trainable / 1e6:.1f}M trainable params")
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=float(job.get("lr", 1e-4)), weight_decay=0.0)
        model.train()

    def val_loss():
        if not val:
            return None
        if fake:
            return round(2.0 / (1 + step * 0.3) + 0.05, 4)
        import torch
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for w in val:
                batch = {k: v.to(model.device) for k, v in example(w).items()}
                tot += float(model(**batch).loss)
        model.train()
        return round(tot / len(val), 4)

    base_lr, warmup = float(job.get("lr", 1e-4)), max(1, int(total_steps * 0.05))
    val_every = max(1, int(job.get("val_every", 50)))
    step, micro, run_loss, t_start = 0, 0, 0.0, time.time()
    status(job_dir, state="running")
    try:
        for epoch in range(epochs):
            wins = windows_for(ds, train_eps, job, rng)
            rng.shuffle(wins)
            status(job_dir, epoch=epoch + 1)
            for w in wins:
                if STOP["flag"] or step >= total_steps:
                    break
                if fake:
                    loss = 2.0 / (1 + step * 0.4) + rng.random() * 0.05
                    time.sleep(0.01)
                else:
                    batch = {k: v.to(model.device) for k, v in example(w).items()}
                    out_ = model(**batch)
                    (out_.loss / accum).backward()
                    loss = float(out_.loss.detach())
                run_loss += loss
                micro += 1
                if micro % accum:
                    continue
                lr = lr_at(step, total_steps, base_lr, warmup)
                if not fake:
                    for g in opt.param_groups:
                        g["lr"] = lr
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                step += 1
                avg = run_loss / accum
                run_loss = 0.0
                rec = {"step": step, "epoch": epoch + 1, "loss": round(avg, 4), "lr": lr,
                       "elapsed": round(time.time() - t_start, 1)}
                if step % val_every == 0 or step == total_steps:
                    rec["val_loss"] = val_loss()
                record(**rec)
                eta = (time.time() - t_start) / step * (total_steps - step)
                log(f"step {step}/{total_steps} epoch {epoch + 1} loss {avg:.4f} lr {lr:.2e}"
                    + (f" val_loss {rec['val_loss']}" if rec.get("val_loss") is not None else "") + f" eta {eta / 60:.1f}min")
                status(job_dir, step=step, loss=round(avg, 4), eta=round(eta))
            if STOP["flag"] or step >= total_steps:
                break
    except Exception:
        traceback.print_exc()
        status(job_dir, state="failed")
        raise
    stopped = STOP["flag"] and step < total_steps
    if step == 0:
        status(job_dir, state="stopped")
        log("stopped before the first optimizer step: nothing saved")
        return
    partial.mkdir(parents=True, exist_ok=True)
    if fake:
        (partial / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "fake": True}))
    else:
        model.save_pretrained(str(partial))
    core.write_json_atomic(partial / "train_config.json", {
        "base_model": str(job["model"]), "dataset": str(ds.root), "cam": cam, "frames": int(job["frames"]),
        "side": int(job.get("side", 448)), "steps": steps_list, "task": job.get("task") or "",
        "prompt_version": core.PROMPT_VERSION, "epochs": epochs, "optimizer_steps": step, "stopped": stopped,
        "train_eps": train_eps, "val_eps": val_eps, "lr": base_lr, "r": int(job.get("r", 16)),
        "alpha": int(job.get("alpha", 32)), "load_4bit": bool(job.get("load_4bit")), "finished": time.time()})
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    log(f"adapter saved: {out}" + ("  (stopped early)" if stopped else ""))
    status(job_dir, state="stopped" if stopped else "done", adapter=str(out))


if __name__ == "__main__":
    main()
