#!/bin/bash
# Final sweep (Dec 13): the full policy (calibrated admission + learned draft-informed eviction, '+lrn') at all eleven
# cache sizes, same protocol as the main sweep (10 benchmark prompts x 3 repetitions, 24 tokens, modes interleaved per
# prompt). Only the default runs alongside it (the paired reference); every other policy's ratio to the default is reused
# from the Dec 11 sessions (sweep_live_v1, sweep_fine_v1). Each session writes a new directory (never overwritten).
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/live_final_v1
BASE=demand@lru,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
PAGED="--page-slots 992 --kv-cache-memory-bytes 2147483648"
R="--tokens 24 --repeats 3 --prompts 10"
mkdir -p $OUT
session() {  # slots modes extra-args...
  local s=$1 m=$2; shift 2
  local o=$OUT/slots$s
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION slots=$s $(date)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --modes $m --eviction-rule enu --adaptive-file $ART $LRN $R "$@" \
     > $o.log 2>&1 || echo "FAILED slots=$s rc=$?"
  echo "=== END slots=$s $(date)"
}
# Most important sizes first (headline, ablation sizes, time-breakdown sizes), then the rest.
session 614  $BASE
session 492  $BASE
session 123  $BASE
session 1984 $BASE $PAGED
session 246  $BASE --timeline 5
session 983  $BASE --timeline 5
session 61   $BASE --timeline 5
session 2976 $BASE --timeline 5 $PAGED
session 369  $BASE
session 737  $BASE
session 860  $BASE
echo ALL_FINAL_SESSIONS_DONE
