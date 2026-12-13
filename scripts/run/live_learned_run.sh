#!/bin/bash
# Cheapest scorer (batched RAN scoring, ranked-candidate victim search, scorers on GPU) + no-draft control, live. New directories only.
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
MODES=demand@lru,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn,new_resid@resid_cal_enu_la1+lrnnd
HO="--tokens 24,96 --prompts 30,5 --repeats 2,2 --prompt-file prompts/workload_v2.jsonl --prompt-split test"
for s in 614 246 983; do
  o=experiments/live_learned_v3/slots$s
  [ -e "$o" ] && { echo "SKIP $o exists"; continue; }
  mkdir -p experiments/live_learned_v3
  echo "=== SESSION slots=$s $(date)"
  .venv-residency/bin/python -u benchmarks/capacity_experiment.py --slots $s --out $o --modes $MODES --eviction-rule enu \
    --adaptive-file scripts/run/policy_artifacts_sweep_v1.json --learned-dir experiments/draft_evict_v1/learned_v1_dist \
    --learned-dir-nodraft experiments/draft_evict_v1/learned_v1_dist_nodraft --learned-horizon 4 --learned-gpu $HO > $o.log 2>&1 || echo "FAILED slots=$s rc=$?"
  echo "=== END slots=$s $(date)"
done
echo ALL_LIVE_LEARNED_V3_DONE
