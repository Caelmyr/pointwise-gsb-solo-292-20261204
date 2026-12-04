#!/usr/bin/env bash
# Restart the NematicWeave workbench serving the N-7 evidence library.
# Findings + imported originals persist in /workspace/microscope-data.
set -euo pipefail
cd /workspace
export NEMATICWEAVE_DATA=/workspace/microscope-data
export NEMATICWEAVE_HOST=127.0.0.1
export NEMATICWEAVE_PORT="${NEMATICWEAVE_PORT:-20692}"
exec python3 scripts/offline_env.py scripts/serve_offline.py
