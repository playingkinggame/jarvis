#!/usr/bin/env bash
# JARVIS: create the virtualenv, install dependencies and start the server.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="python3"
if ! command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[setup] Creating .venv with $PYTHON_BIN"
    "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[setup] Installing dependencies"
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "[setup] Created .env from .env.example - add your API keys before chatting."
fi

export PYTHONUTF8=1
exec python main.py
