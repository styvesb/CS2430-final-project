#!/bin/bash
# Live demo of the main findings: one session at 10% of the experts (614 of 6,144 slots), cold cache, 24 tokens,
# comparing the default (demand loading + LRU), ENU eviction alone and our policy (calibrated admission + learned
# draft-informed eviction) on a few benchmark prompts. Same runner, frozen artifacts and checks as the report.
#
#   bash scripts/demo/run_demo.sh            # load the model, then run straight away (~9 min load + ~4 min requests)
#   bash scripts/demo/run_demo.sh --wait     # load the model, then wait for Enter before running any request
#   PROMPTS=4 bash scripts/demo/run_demo.sh  # number of benchmark prompts (default 3)
#
# Every run writes a new directory under experiments/demo/ and never overwrites one.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
PY=.venv-residency/bin/python
OUT=experiments/demo/slots614_$(date -u +%Y%m%dT%H%M%SZ)
MODES=demand@lru,demand@enu,new_resid@resid_cal_enu_la1+lrn
mkdir -p experiments/demo
echo "=== Demo session: 614 slots (10% of experts), ${PROMPTS:-3} prompts, 24 tokens, cold cache"
echo "=== Policies: default (LRU) | ENU only | ours (admission + learned draft-informed eviction)"
echo "=== Output: $OUT"
$PY -u benchmarks/capacity_experiment.py --slots 614 --out "$OUT" --modes $MODES \
    --eviction-rule enu --adaptive-file scripts/run/policy_artifacts_sweep_v1.json \
    --learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu \
    --tokens 24 --repeats 1 --prompts "${PROMPTS:-3}" "$@" 2>&1 \
  | grep --line-buffered -E '^(STARTUP_SECONDS|REQUESTS_START|614 |COMPLETE|===|WARNING: |Traceback|  File|[A-Za-z]*Error)' \
  | $PY -u scripts/demo/progress.py "${PROMPTS:-3}" "$@"
$PY scripts/demo/summarize.py "$OUT"
