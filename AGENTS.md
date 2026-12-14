# AGENTS.md — install and run Task Progress GUI

You are an AI coding agent. A person pointed you at this file, usually with
"https://github.com/Seungtae451/task_progress_gui/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘".
Do the steps below yourself, in order, without asking unless a step says **ASK**. Talk to the person in their language
(Korean by default). The person's manual is `docs/MANUAL.md` (Korean).

What this is: a local browser tool (`tpg/app.py`, Python standard library server on `127.0.0.1:7900`) that predicts robot
task progress and success from LeRobot dataset videos with a local vision-language model, zero-shot or with LoRA.

Rules:
- No `sudo`, no changes to shell profiles, global git config or system Python. Everything goes into `.venv` in the clone.
- Never modify a LeRobot dataset folder yourself. Loading only reads it; labels the person sets go to `meta/progress_labels.json`.
- Do not download a model (tens of GB) without **ASK**. Do not start training without **ASK** (it occupies the GPU for hours).
- Do not disable TLS verification, do not bind the server to anything but 127.0.0.1.
- Report exactly what you did and verified; if a step failed, show the error output.

## Step 1 — Where am I?

```bash
uname -sm; echo "SSH=${SSH_CONNECTION:-none} DISPLAY=${DISPLAY:-none}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
env | grep -iE '^(PIP_INDEX_URL|PYPI_MIRROR|SSL_CERT_FILE)=' || true
```

- Not Linux x86_64 → setup installs from PyPI/mirror instead of `wheels/`; it still works if packages are reachable.
- Remote (SSH set, or no DISPLAY) → run with `--no-browser` and give the person the tunnel command in Step 5.
- A company mirror in `PIP_INDEX_URL` → pass it as `PYPI_MIRROR=<url>` in Step 3.

## Step 2 — Get the code

If the current directory is already this repository (`git remote get-url origin` ends in `task_progress_gui(.git)`):
`git pull --ff-only`. Otherwise `git clone https://github.com/Seungtae451/task_progress_gui.git && cd task_progress_gui`.
If `git pull` refuses because of local changes, **ASK**.

## Step 3 — Install

```bash
bash scripts/setup.sh            # add PYPI_MIRROR=... / SSL_CERT_FILE=... in front when needed
```

Success = output ends with `selftest ok` and `Done.`. With a GPU, the "Checks" block must show `GPU ok: ...`.
On failure, find the cause in `docs/MANUAL.md` §11 and retry with the variable it names (`PYPI_MIRROR`, `SSL_CERT_FILE`,
`APP_CUDA=cu12`, `SKIP_TORCH=1`). Report the last 40 lines if it still fails.

## Step 4 — Models

```bash
find models -maxdepth 2 -name config.json 2>/dev/null || echo "no models/"
```

If none: **ASK** whether to download (`bash scripts/download_models.sh` = Qwen/Qwen3.8-27B, about 55 GB; `qwen3.5-9b` about
19 GB). Without Hugging Face access, tell the person to download elsewhere and copy the folder to `models/`.

## Step 5 — Run

```bash
bash scripts/run_gui.sh [--dataset <folder with meta/info.json>] [--no-browser]
```

Remote: tell the person to run `ssh -N -L 7900:127.0.0.1:7900 <user>@<server>` on their PC and open http://localhost:7900/.
Recommend `tmux` for long jobs. Then point them to `docs/MANUAL.md` §6–8 (label → predict/evaluate → train).
