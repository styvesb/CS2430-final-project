#!/bin/bash
# Fifth follow-up chain (2026-12-16, approved by the user): the two live items of the report's Section 6.
# Every session writes a new directory.
#   perlayer_tok96 / flat_equal_tok96   per-layer LRU (48 pages, default only) against the single pool with the same
#                                       slots (default, ENU only, ours) at 96 tokens on the 30 held-out test prompts
#   heldout71                           the whole test-split pool (71 prompts of at most 900 characters), cold, 24 tokens,
#                                       six policies in one session, as scripts/run/sweep_heldout614_run.sh plus ours and +lrnnd
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_v1
THREE=demand@lru,demand@enu,new_resid@resid_cal_enu_la1+lrn
SIX=demand@lru,demand@enu,new_ridge@lru,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn,new_resid@resid_cal_enu_la1+lrnnd
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
ND="--learned-dir-nodraft experiments/draft_evict_v1/learned_v1_dist_nodraft"
HELD="--prompt-file prompts/workload_v2.jsonl --prompt-split test --repeats 1"
echo "=== CHAIN 5 START $(date -u)"
run() {  # group slots args...
  local g=$1 s=$2; shift 2
  local o=$OUT/$g/slots$s
  mkdir -p $OUT/$g
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION $g slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --adaptive-file $ART --eviction-rule enu "$@" > $o.log 2>&1 || echo "FAILED $g slots=$s rc=$?"
  echo "=== END $g slots=$s $(date -u)"
}
for sp in "624 13" "960 20"; do
  set -- $sp
  run perlayer_tok96   $1 --modes demand@lru --tokens 96 $HELD --prompts 30 --page-slots $2
  run flat_equal_tok96 $1 --modes $THREE $LRN --tokens 96 $HELD --prompts 30
done
for s in 614 246 983; do run heldout71 $s --modes $SIX $LRN $ND --tokens 24 $HELD --prompts 71; done
echo ALL_FOLLOWUP5_SESSIONS_DONE
