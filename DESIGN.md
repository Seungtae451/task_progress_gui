# Task Progress GUI — design

## Intent
Predict **task progress (0–100 %)** and **success** from robot episode video with a local vision-language model, zero-shot
or after LoRA fine-tuning on the user's own labels, on one RTX PRO 6000 (Blackwell, 96 GB). Same delivery pattern as the
user's other tools (bypass_samsung skill): GitHub clone → `scripts/setup.sh` (offline wheels) → `scripts/run_gui.sh`,
stdlib HTTP server on 127.0.0.1, Korean UI and docs.

## Source of truth
- Dataset reading (v2.1 / v3 layout, `video_path` / `data_path` templates, v3 `from_timestamp` cuts) follows
  `subtask_labeling_gui/subtask_label_gui.py` (`Dataset`), which was checked against lerobot 0.7.0.
- Subtask labels are read from that tool's outputs: `meta/subtask_annotations.json` (approved episodes only) and the
  official `language_persistent` column (rows with `style == "subtask"`, start-only; end = next start / episode end).
- Server, job, stop and selftest patterns: `bypass_github/skills/bypass_samsung/references/app-pattern.md`,
  `pi0.5_analyzer/pi05_analyzer/app.py` (subprocess jobs in `runs/<job>/`).
- Model loading: transformers `AutoModelForImageTextToText` + `AutoProcessor.apply_chat_template` with interleaved
  `{"type":"image"}` items (transformers 5.27.1 ships `qwen3_5`, `qwen4`, `gemma4`, `qwen3_vl`). LoRA: peft 0.22.0.

## Non-goals
- No network at run time (`HF_HUB_OFFLINE=1` etc. before any import, `local_files_only=True`).
- No writes into dataset files except `meta/progress_labels.json`. Videos and `data/*.parquet` are read-only.
- No multi-GPU, no vLLM serving, no regression/classification heads (see "Considered").

## Decisions
- **Repository**: new private repo `task_progress_gui` (user chose a new repo over adding to subtask_labeling_gui).
- **Port** 7900 (taken: 7861, 7862, 7870, 7880, 7889, 7890, 8090).
- **Task formulation**: one model call sees N timestamped frames from episode start up to "now" and answers
  `{"progress":[p_1..p_N],"success":bool}` — dense per-frame progress (like Robometer's per-frame head) in plain text, so the
  same prompt, parser and metrics serve zero-shot and LoRA. Modes: `full` (one call over the whole episode) and `online`
  (M calls on growing prefixes = live monitoring).
- **Targets** (my call, documented in MANUAL §9): base = stage-based `(k + frac)/K` with subtask segments, else `t/T`;
  progress = base × final_progress (100 for success, user-entered for failures). success(t) = episode success and
  progress ≥ 95 %. Episodes without a final progress are skipped for training.
- **Training windows**: per episode per epoch `windows` random prefixes (first always the full episode, 40 % full), frames
  evenly spaced on [0, end] incl. the last frame. Loss on answer tokens only: prompt via `apply_chat_template(...,
  add_generation_prompt=True)`, answer suffix = exact text the template appends for the assistant turn (fallback answer+eos).
  Per-token side tensors (`token_type_ids`, `mm_token_type_ids`) are extended with zeros.
- **LoRA targets**: every `nn.Linear` in the language model by full name (vision tower / projector / lm_head excluded), so
  hybrid Gated-DeltaNet layers of Qwen3.5/3.8 (`linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj` …) are covered too.
  bf16 by default, `--load_4bit` = QLoRA via bitsandbytes. Gradient checkpointing on. AdamW, warmup 5 %, cosine, clip 1.0.
- **Jobs**: prediction and training are subprocesses (`tpg/workers/*.py`, same `.venv` python) writing `status.json`,
  `log.txt`, `predictions.jsonl` / `metrics.jsonl`. One GPU job at a time. Stop = SIGINT (finish step, save adapter) →
  SIGTERM → SIGKILL on the process group. Adapter is written to `<name>.partial` then renamed.
- **Metrics** recomputed from the current labels on every view: MAE, final error, VOC (Spearman of progress vs time),
  success accuracy / precision / recall, split into train/val. Split = stable hash of (seed, episode).
- **Packaging**: base wheels (numpy, av, pyarrow, pillow) + ML wheels (transformers, peft, accelerate,
  flash-linear-attention, their pure-Python deps; `requirements-ml.txt`, installed `--no-deps`) are vendored (156 MB, no file
  > 95 MB). torch + torchvision come from PyPI/mirror: driver < 580 → `torch==2.10.0 torchvision==0.25.0` (cu128,
  supports Blackwell), else newest. torchvision is required: transformers 5 image processors import it.
  bitsandbytes is best-effort from the mirror.
- **Model picks** (checked on the web, Dec 2026): Qwen3.8-27B (Aug 2026, dense, image+video, Apache 2.0) default;
  Qwen3.5-9B for fast iteration; Gemma 4 31B IT for comparison.

## Considered and not chosen
- **Robometer-4B** (lerobot/Robometer-4B, Qwen3-VL-4B + progress/success heads, RSS 2026): purpose-built and strong, but
  LeRobot's integration is inference-only and needs the lerobot package; good candidate for a later "baseline" button.
- **Regression / classification heads on hidden states**: more sample-efficient, but a separate code path per architecture
  and not usable zero-shot. Text JSON keeps one path for all models.
- **Native video input** (`{"type":"video"}`): not uniform across Qwen / Gemma processors; timestamped images are.
- **vLLM** for faster batch prediction: large extra dependency for the offline server; transformers is enough at this scale.

## Verified here (no GPU)
- `--selftest`: fake v2.1 + v3 datasets (frame-identity markers), targets, parsing edge cases, metrics, labels/split
  persistence, HTTP API incl. Host check and Range, predict/train jobs end to end with a fake model, stop → adapter saved.
- Real code paths with a tiny random **Qwen3.5-architecture** model (Gated DeltaNet + full attention, built locally) on CPU,
  in a venv made by `setup.sh` (`APP_CUDA=cu12`: torch 2.10.0, all ML wheels offline, `--no-deps`): zero-shot prediction,
  LoRA training (31 Linear targets incl. linear-attention projections), adapter save/reload, online mode, evaluation.
  Overfit check: after training the tiny model answers exactly in the trained JSON format (`{"progress":[0,48,96],...}`).
- Browser (Playwright): load, import success column, label, predict all, train, job views; no console errors.

## Open risks
- Not run on the RTX PRO 6000 or with real Qwen3.8 / Qwen3.5 / Gemma 4 weights: official chat templates, real VRAM use and
  speed (MANUAL numbers are estimates) are unverified. Gemma 4's processor path is untested.
- flash-linear-attention kernels on Blackwell untested; without them Qwen3.5/3.8 fall back to a slow PyTorch path.
- Zero-shot accuracy of general VLMs on fine-grained progress is unknown; LoRA quality depends on label quantity.
- bitsandbytes may be missing from the company mirror (only QLoRA / 4-bit need it).
