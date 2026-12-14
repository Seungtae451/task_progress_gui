#!/usr/bin/env bash
# One-time setup (Linux). Safe to re-run. Creates .venv (Python 3.12) with the GUI packages (requirements.txt) and,
# when an NVIDIA GPU is present, PyTorch + torchvision and the model packages (requirements-ml.txt: transformers, peft,
# accelerate, flash-linear-attention ...).
#
#   git clone https://github.com/Seungtae451/task_progress_gui.git && cd task_progress_gui
#   bash scripts/setup.sh
#
# Restricted networks: everything Python needs is in this repository (wheels/), so on Linux x86_64 + Python 3.12 the
# packages install with no network. uv is in wheels/tools/. Only Python 3.12 itself must exist (system python3.12,
# else uv downloads it once).
#   - Python download blocked:  sudo apt-get install -y python3.12   or  UV_PYTHON_INSTALL_MIRROR=<mirror>
#                               or PYTHON=/path/to/python3.10+  (packages then come from PyPI / PYPI_MIRROR)
#   - Company PyPI mirror:      PYPI_MIRROR=https://<mirror>/.../simple
#   - Internal CA:              SSL_CERT_FILE=/path/to/company-ca-bundle.pem
#   - Skip the GPU part (labels only): SKIP_TORCH=1     Force a CUDA build: APP_CUDA=cu12|cu13
#   - PyTorch (~3 GB) is NOT in this repository: it comes from PyPI or PYPI_MIRROR. Everything else is in wheels/.
#   - Skip bitsandbytes (4-bit / QLoRA, from PyPI or the mirror): SKIP_BNB=1
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
APP_MAIN="tpg/app.py"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\n\033[1;33m%s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }

export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}"
MIRROR="${PYPI_MIRROR:-}"
[ -n "$MIRROR" ] && { export UV_DEFAULT_INDEX="$MIRROR" PIP_INDEX_URL="$MIRROR"; echo "Using PyPI mirror: $MIRROR"; }
if [ -n "${SSL_CERT_FILE:-}" ]; then
  [ -f "$SSL_CERT_FILE" ] || die "SSL_CERT_FILE=$SSL_CERT_FILE does not exist"
  export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE" CURL_CA_BUNDLE="$SSL_CERT_FILE"
fi
# A PYTHONPATH from ROS / conda leaks foreign packages into the venv. Ignore it (run_gui.sh does the same).
if [ -n "${PYTHONPATH:-}" ] || [ -n "${PYTHONHOME:-}" ]; then
  echo "Ignoring PYTHONPATH=${PYTHONPATH:-} PYTHONHOME=${PYTHONHOME:-}"; unset PYTHONPATH PYTHONHOME
fi
unset PIP_NO_BUILD_ISOLATION UV_NO_BUILD_ISOLATION
ARCH="$(uname -m)"
IDX=(); [ -n "$MIRROR" ] && IDX=(--index-url "$MIRROR")

say "Vendored wheels (wheels/)"
# Files over GitHub's 100 MB limit are stored as <name>.whl.part00, .part01, ...; join them before the hash check.
for first in wheels/*.whl.part00 wheels/*/*.whl.part00; do
  [ -e "$first" ] || continue
  whl="${first%.part00}"
  [ -f "$whl" ] || { cat "$whl".part* > "$whl.tmp" && mv "$whl.tmp" "$whl"; }
done
(cd wheels && sha256sum -c --quiet SHA256SUMS) || die "wheels/ is incomplete or corrupted (interrupted clone?). Run: git pull"
echo "ok  $(find wheels -name '*.whl' | wc -l) wheels, SHA256 checked"

say "uv (Python environment manager)"
export PATH="$ROOT/.tools/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  if [ "$ARCH" = "x86_64" ] && ls wheels/tools/uv-*.whl >/dev/null 2>&1; then
    echo "Installing uv from wheels/tools/ (no network) into .tools/bin"
    mkdir -p .tools/bin
    if command -v python3 >/dev/null; then
      python3 - "$ROOT" <<'PY'
import glob, os, sys, zipfile
root = sys.argv[1]
whl = sorted(glob.glob(os.path.join(root, "wheels/tools/uv-*.whl")))[-1]
with zipfile.ZipFile(whl) as z:
    for name in z.namelist():
        if name.endswith("/scripts/uv"):
            dst = os.path.join(root, ".tools/bin/uv")
            with open(dst, "wb") as f:
                f.write(z.read(name))
            os.chmod(dst, 0o755)
PY
    elif command -v unzip >/dev/null; then
      unzip -o -j -q wheels/tools/uv-*.whl '*/scripts/uv' -d .tools/bin && chmod +x .tools/bin/uv
    else
      die "Need python3 or unzip to unpack uv:  sudo apt-get install -y python3"
    fi
  else
    curl -LsSf --max-time 60 https://astral.sh/uv/install.sh | sh || python3 -m pip install --user uv \
      || die "Could not install uv. Install it manually: https://docs.astral.sh/uv/"
  fi
fi
uv --version
uv help 2>/dev/null | grep -q -- --system-certs || export UV_NATIVE_TLS=1  # name in uv < 0.9

say "Python"
PY="${PYTHON:-3.12}"
if [ -z "${PYTHON:-}" ] && ! uv python find 3.12 >/dev/null 2>&1; then
  echo "No Python 3.12 found; uv downloads one (about 30 MB)."
  uv python install 3.12 || die "Could not get Python 3.12.
 - Ubuntu 24.04:  sudo apt-get install -y python3.12
 - Ubuntu 22.04:  sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install -y python3.12
 - or a mirror:   UV_PYTHON_INSTALL_MIRROR=<mirror> bash scripts/setup.sh
 - or any Python 3.10+:  PYTHON=/usr/bin/python3 bash scripts/setup.sh"
fi
uv venv --allow-existing -p "$PY" .venv
VER="$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "venv: .venv (Python $VER)"

say "Packages"
export VIRTUAL_ENV="$ROOT/.venv"
if [ "$ARCH" = "x86_64" ] && [ "$VER" = "3.12" ] \
   && uv pip install --offline --no-index --find-links wheels -r requirements.txt; then
  echo "Installed from wheels/ (offline)."
else
  echo "Vendored wheels do not fit ($ARCH, Python $VER); installing from ${MIRROR:-PyPI}."
  uv pip install "${IDX[@]}" --find-links wheels -r requirements.txt || die "Package install failed.
 Company network:  PYPI_MIRROR=https://<mirror>/.../simple bash scripts/setup.sh
 Internal CA:      SSL_CERT_FILE=/path/to/ca-bundle.pem bash scripts/setup.sh"
fi

# ---- GPU part: PyTorch + torchvision (from PyPI / mirror), then the vendored model packages ----------------------
say "PyTorch + torchvision (GPU)"
# Not vendored (~3 GB). Goes into .venv only; system CUDA and driver are never touched. Labels / GUI work without it.
HAVE_TORCH=0
if [ "${SKIP_TORCH:-0}" = "1" ]; then
  echo "SKIP_TORCH=1: no PyTorch (labels and GUI only; prediction/training disabled)."
elif ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo "No NVIDIA GPU / driver found: no PyTorch (labels and GUI only). Force it with APP_CUDA=cu12|cu13."
  [ -n "${APP_CUDA:-}" ] && HAVE_TORCH=1
else
  HAVE_TORCH=1
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi
if [ "$HAVE_TORCH" = 1 ]; then
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)"
  flavor="${APP_CUDA:-}"
  [ -z "$flavor" ] && { [ "${drv:-0}" -lt 580 ] && flavor=cu12 || flavor=cu13; }
  # cu12: torch 2.10.0 = last PyPI build for CUDA 12 (12.8: driver >= 570 for Blackwell, e.g. RTX PRO 6000).
  # cu13: newest PyPI torch (driver >= 580). torchvision must match torch (the image processors need it).
  if [ "$flavor" = "cu12" ]; then TORCH=(torch==2.10.0 torchvision==0.25.0); else TORCH=(torch torchvision); fi
  echo "Driver ${drv:-?} -> $flavor (${TORCH[*]})"
  if .venv/bin/python -c "import torch, torchvision, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
     && [ "$(cat .venv/.cuda_flavor 2>/dev/null)" = "$flavor" ]; then
    echo "PyTorch already installed."
  elif uv pip install "${IDX[@]}" "${TORCH[@]}"; then
    echo "$flavor" > .venv/.cuda_flavor
  else
    warn "PyTorch install failed (network?). Labels and the GUI still work; prediction/training need it.
 Company network:  PYPI_MIRROR=https://<mirror>/.../simple bash scripts/setup.sh"
    HAVE_TORCH=0
  fi
fi
if [ "$HAVE_TORCH" = 1 ]; then
  say "Model packages (wheels/, offline)"
  # --no-deps: torch is already there and must not be replaced by the resolver.
  uv pip install --offline --no-index --find-links wheels --no-deps -r requirements-ml.txt \
    || uv pip install "${IDX[@]}" --find-links wheels --no-deps -r requirements-ml.txt \
    || die "Model packages failed to install. Send the last 40 lines of this output."
  if [ "${SKIP_BNB:-0}" != "1" ] && ! .venv/bin/python -c "import bitsandbytes" 2>/dev/null; then
    uv pip install "${IDX[@]}" --no-deps bitsandbytes \
      || warn "bitsandbytes not installed (only needed for 4-bit / QLoRA). Retry later: bash scripts/setup.sh"
  fi
fi
# --------------------------------------------------------------------------------------------------------------------

say "Checks"
.venv/bin/python - <<'PY'
import importlib, re
for line in open("requirements.txt"):
    line = line.split("#")[0].strip()
    if not line:
        continue
    name = re.split(r"[<>=!~\[ ;]", line)[0]
    mod = {"av": "av", "pyyaml": "yaml", "opencv-python": "cv2", "pillow": "PIL"}.get(name.lower(), name.replace("-", "_"))
    m = importlib.import_module(mod)
    print(f"{name} {getattr(m, '__version__', '?')}")
PY
if [ "$HAVE_TORCH" = 1 ]; then
  .venv/bin/python - <<'PY'
import torch, torchvision, transformers, peft, accelerate
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), torchvision {torchvision.__version__}, "
      f"transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU ok: {p.name}, {p.total_memory / 2**30:.0f} GB, bf16 {torch.cuda.is_bf16_supported()}")
else:
    print("WARNING: torch does not see the GPU (driver too old for this CUDA build? try APP_CUDA=cu12)")
try:
    import fla  # noqa: F401  fast Gated DeltaNet kernels for Qwen3.5 / Qwen3.8
    print("flash-linear-attention ok")
except Exception as exc:
    print(f"flash-linear-attention not usable ({type(exc).__name__}): Qwen3.5/3.8 run on the slower PyTorch path")
PY
fi
ls -d models/*/ 2>/dev/null | sed 's/^/model folder: /' || echo "No models/ yet: see docs/MANUAL.md (3. 모델 준비)"
.venv/bin/python "$APP_MAIN" --selftest

say "Done. Start the GUI with:  bash scripts/run_gui.sh"
