#!/usr/bin/env bash
# Start the GUI on http://127.0.0.1:7900/ (extra args pass through, e.g. --port 7863 --no-browser).
# Remote server:  ssh -N -L 7900:127.0.0.1:7900 <user>@<server>   then open http://localhost:7900/ on your PC.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "Run setup first:  bash scripts/setup.sh"; exit 1; }
# ROS / conda PYTHONPATH would leak foreign packages into the environment.
[ "${TPG_KEEP_PYTHONPATH:-0}" = "1" ] || unset PYTHONPATH PYTHONHOME
exec .venv/bin/python tpg/app.py "$@"
