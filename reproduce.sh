#!/usr/bin/env bash
# One-shot reproduction (equivalent to `make all`).
set -euo pipefail
cd "$(dirname "$0")"
make all "$@"
