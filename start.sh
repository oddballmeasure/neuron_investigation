#!/usr/bin/env bash
# Starts the Neuron Explorer at http://127.0.0.1:8000 (macOS / Linux).
# First time: see "Setup" in README.md.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Apple GPU: run the rare unsupported op on the CPU instead of failing
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "No .venv found. Run the setup steps in README.md first." >&2
  exit 1
fi
( sleep 5; if command -v open >/dev/null; then open http://127.0.0.1:8000; elif command -v xdg-open >/dev/null; then xdg-open http://127.0.0.1:8000; fi ) >/dev/null 2>&1 &
exec "$PY" app/server.py
