#!/bin/bash
# Overnight sweep (Dec 11). Sessions run one after another; each writes to a new directory (never overwritten).
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
MAIN=demand@lru,demand@enu,new_ridge@lru,new_resid@resid_cal_enu_la1,oraclexbel@lru
ABL=$MAIN,new_resid@lru,new_resid@resid_cal,new_resid@resid_cal_enu,new_ridge@cal_enu_la1
session() {  # slots modes outdir extra-args...
  local s=$1 m=$2 o=$3; shift 3
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION slots=$s out=$o $(date)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --modes $m --eviction-rule enu --adaptive-file $ART "$@" \
     > $o.log 2>&1 || echo "FAILED slots=$s rc=$?"
  echo "=== END slots=$s $(date)"
}
PAGED="--page-slots 992 --kv-cache-memory-bytes 2147483648"
R="--tokens 24 --repeats 3 --prompts 10 --timeline 5"
session 61   $MAIN experiments/sweep_live_v1/slots61   $R
session 123  $ABL  experiments/sweep_live_v1/slots123  $R
session 246  $MAIN experiments/sweep_live_v1/slots246  $R
session 492  $ABL  experiments/sweep_live_v1/slots492  $R
session 983  $MAIN experiments/sweep_live_v1/slots983  $R
session 1984 $ABL  experiments/sweep_live_v1/slots1984 $R $PAGED
session 2976 $MAIN experiments/sweep_live_v1/slots2976 $R $PAGED
# held-out test-split prompts (24 tokens, 30 prompts x1) plus longer generation (96 tokens, first 5 prompts x2)
HO="--tokens 24,96 --prompts 30,5 --repeats 1,2 --prompt-file prompts/workload_v2.jsonl --prompt-split test"
session 246 $MAIN experiments/sweep_heldout_v1/slots246 $HO
session 983 $MAIN experiments/sweep_heldout_v1/slots983 $HO
echo ALL_SWEEP_SESSIONS_DONE
