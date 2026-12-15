#!/bin/bash
# Fourth follow-up chain (2026-12-15, approved by the user after the noon window): no-draft control with a warm cache.
# Every session writes a new directory.
#   nodraft_check        cold, 614 slots, default + no-draft control on the 30 held-out test prompts: its copies/request
#                        should reproduce the team's Table 7 value (9,327) before the warm sessions are trusted
#   warm_heldout_nodraft as followup_v1/warm_heldout (30 held-out test prompts, 24 tokens, cache kept across requests)
#                        with the no-draft control (+lrnnd) added as a fifth policy, as in scripts/run/live_learned_run.sh
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_v1
ND=new_resid@resid_cal_enu_la1+lrnnd
FIVE=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn,$ND
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-dir-nodraft experiments/draft_evict_v1/learned_v1_dist_nodraft --learned-horizon 4 --learned-gpu"
HELD="--prompt-file prompts/workload_v2.jsonl --prompt-split test --repeats 1 --prompts 30"
echo "=== CHAIN 4 START $(date -u)"
run() {  # group slots args...
  local g=$1 s=$2; shift 2
  local o=$OUT/$g/slots$s
  mkdir -p $OUT/$g
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION $g slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --adaptive-file $ART --eviction-rule enu "$@" > $o.log 2>&1 || echo "FAILED $g slots=$s rc=$?"
  echo "=== END $g slots=$s $(date -u)"
}
run nodraft_check 614 --modes demand@lru,$ND $LRN --tokens 24 $HELD
for s in 614 246 983; do run warm_heldout_nodraft $s --modes $FIVE $LRN --tokens 24 $HELD --warm; done
echo ALL_FOLLOWUP4_SESSIONS_DONE
