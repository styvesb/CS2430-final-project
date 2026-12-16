#!/bin/bash
# Follow-up runs (2026-12-15), in priority order. Every session writes a new directory and is skipped if it exists.
#   warm_bench    cache kept across requests; ten benchmark prompts, three rotations of the sequence (same prompts as paired_final_v1)
#   warm_heldout  cache kept across requests; 30 held-out test prompts, one sequence
#   fixes         item 3: the paired run of paired_final_v1 with the host-path fixes on (--group-fastpath --async-remap)
#   tok96         96-token requests on 30 held-out test prompts
#   next / next_fixes   item 2: next-pass ridge head used for eviction (rule enu_next), original host path / with fixes;
#                 'demand' under enu_next is plain ENU, 'demand@lru' the default, so each session carries both references
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_v1
FOUR=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn
NEXT=demand@lru,demand,next_ridge
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
ENU="--modes $FOUR --eviction-rule enu $LRN"
NXT="--modes $NEXT --eviction-rule enu_next --next-head-gpu"
BENCH="--tokens 24 --repeats 3 --prompts 10"
HELD="--prompt-file prompts/workload_v2.jsonl --prompt-split test --repeats 1 --prompts 30"
FIX="--group-fastpath --async-remap"
mkdir -p $OUT
run() {  # group slots args...
  local g=$1 s=$2; shift 2
  local o=$OUT/$g/slots$s
  mkdir -p $OUT/$g
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION $g slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --adaptive-file $ART "$@" > $o.log 2>&1 || echo "FAILED $g slots=$s rc=$?"
  echo "=== END $g slots=$s $(date -u)"
}
for s in 614 246 983; do run warm_bench   $s $ENU $BENCH --warm; done
for s in 614 246 983; do run warm_heldout $s $ENU --tokens 24 $HELD --warm; done
for s in 614 246 983; do run fixes        $s $ENU $BENCH $FIX; done
run tok96 614 $ENU --tokens 96 $HELD
for s in 614 246 983; do run next         $s $NXT $BENCH; done
for s in 614 246 983; do run next_fixes   $s $NXT $BENCH $FIX; done
echo ALL_FOLLOWUP_SESSIONS_DONE
