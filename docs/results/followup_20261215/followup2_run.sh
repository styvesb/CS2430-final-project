#!/bin/bash
# Second follow-up chain (2026-12-15), started when the first chain ends. No session starts after its cut-off
# (all GPU work must be finished by 17:00 UTC = noon local). Every session writes a new directory.
#   perlayer    one pool per layer (48 pages; the default then is per-layer LRU): 13, 21 and 8 slots per layer
#   flat_equal  the usual single pool with the same number of slots, for an equal-memory comparison
#   tok96       96-token requests on 30 held-out test prompts at 4% and 16% (10% is in followup_v1)
#   warm_fixes  cache kept across requests with the host-path fixes on
#   top8        draft top-8 + LRU at the sizes the report's main table leaves empty
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_v1
FOUR=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn
THREE=demand@lru,demand@enu,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
BENCH="--tokens 24 --repeats 3 --prompts 10"
HELD="--prompt-file prompts/workload_v2.jsonl --prompt-split test --repeats 1 --prompts 30"
FIX="--group-fastpath --async-remap"
while tmux has-session -t followup 2>/dev/null; do sleep 20; done
echo "=== CHAIN 2 START $(date -u)"
mkdir -p $OUT
run() {  # cutoff(HHMM UTC) group slots args...
  local cut=$1 g=$2 s=$3; shift 3
  local o=$OUT/$g/slots$s
  mkdir -p $OUT/$g
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  if [ "$(date -u +%Y%m%d%H%M)" -gt "20261215$cut" ]; then echo "SKIP $g slots=$s: past cut-off $cut UTC"; return; fi
  echo "=== SESSION $g slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --adaptive-file $ART --eviction-rule enu "$@" > $o.log 2>&1 || echo "FAILED $g slots=$s rc=$?"
  echo "=== END $g slots=$s $(date -u)"
}
for sp in "624 13" "1008 21" "384 8"; do
  set -- $sp
  run 1625 perlayer   $1 --modes $THREE $LRN $BENCH --page-slots $2
  run 1625 flat_equal $1 --modes $THREE $LRN $BENCH
done
for s in 246 983; do run 1545 tok96 $s --modes $FOUR $LRN --tokens 96 $HELD; done
for s in 614 246 983; do run 1625 warm_fixes $s --modes $FOUR $LRN $BENCH --warm $FIX; done
for s in 614 369 737 860; do run 1635 top8 $s --modes demand@lru,new_ridge@lru $BENCH; done
echo ALL_FOLLOWUP2_SESSIONS_DONE
