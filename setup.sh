#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    "${PYTHON:-python3.12}" -m venv .venv
fi
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python restore_weights.py
.venv/bin/python scripts/prepare_benchmarks.py
.venv/bin/python check_environment.py
echo "Setup complete. Start the simulator with sh run_app.sh"
