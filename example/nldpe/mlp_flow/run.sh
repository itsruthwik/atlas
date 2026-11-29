#!/usr/bin/env bash
# The ATLAS flow of this folder in one command: ./run.sh [--new-inputs]
# It runs run.py with atlas's Python (atlas/.venv). run.py finds Catapult by MGC_HOME, by the install path of
# en4230429l, or by PATH; without Catapult the flow stops after gemm-ip-gen. Questa must be on PATH for the cosim.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$here/../../../.venv/bin/python" "$here/run.py" "$@"
