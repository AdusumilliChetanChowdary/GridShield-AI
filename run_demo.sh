#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
exec sh run_app.sh --demo --port 5001 "$@"
