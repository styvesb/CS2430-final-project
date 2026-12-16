#!/bin/bash
# Smoke tests (a few requests each, 614 slots) of the three configurations the follow-up runs need:
# warm cache with the learned policy, host-path fixes with the adaptive policies, next-pass head eviction.
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_smoke_v1
FOUR=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
mkdir -p $OUT
run() {  # name args...
  local n=$1; shift
  if [ -e "$OUT/$n" ]; then echo "SKIP $n exists"; return; fi
  echo "=== SMOKE $n $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots 614 --out $OUT/$n --adaptive-file $ART "$@" > $OUT/$n.log 2>&1 && echo "OK $n" || echo "FAILED $n rc=$?"
  echo "=== END $n $(date -u)"
}
run warm  --modes $FOUR --eviction-rule enu $LRN --tokens 24 --repeats 1 --prompts 3 --warm
run fixes --modes $FOUR --eviction-rule enu $LRN --tokens 24 --repeats 1 --prompts 2 --group-fastpath --async-remap
run next  --modes demand@lru,demand,next_ridge --eviction-rule enu_next --next-head-gpu --tokens 24 --repeats 1 --prompts 2
echo ALL_SMOKE_DONE
