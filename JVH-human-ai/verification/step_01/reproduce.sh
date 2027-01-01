#!/usr/bin/env bash
# Reviewed non-destructive reproducibility script for Step 01 (qwen3:1.7b)
# Does NOT delete user data, reset Git state, install packages, or modify OS settings.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$APP_DIR"
PY="${APP_DIR}/.venv/bin/python3"

export JVH_MODEL="qwen3:1.7b"
export JVH_NUM_CTX="4096"
export JVH_TIMEOUT_S="120.0"

echo "1) Verify suite SHA-256"
sha256sum verification/step_01/test_suite_100.jsonl

echo "2) Offline compile & Step 01 unit tests"
"$PY" -m compileall -q jvh main.py app.py rag.py tests
"$PY" -m unittest tests/test_step01_qwen17b_fixes.py test_profile_memory.py -v

echo "3) Run Config A (raw qwen3:1.7b), Config C (JVH after), hardware bench & scorer"
"$PY" verification/step_01/run_step01_eval.py --config A --out verification/step_01/raw_base_qwen17b.jsonl
"$PY" verification/step_01/run_step01_eval.py --config C --out verification/step_01/raw_jvh_after.jsonl
"$PY" verification/step_01/run_hw_bench.py
"$PY" verification/step_01/score_step01.py
