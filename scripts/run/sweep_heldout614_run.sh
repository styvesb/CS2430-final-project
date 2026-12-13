#!/bin/bash
# Held-out (test split) check at the best cache size from the fine sweep (614 slots = 10%). New directory only.
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
o=experiments/sweep_heldout_v1/slots614
[ -e "$o" ] && { echo "SKIP $o exists"; exit 0; }
echo "=== SESSION slots=614 heldout $(date)"
.venv-residency/bin/python -u benchmarks/capacity_experiment.py --slots 614 --out $o \
  --modes demand@lru,demand@enu,new_ridge@lru,new_resid@resid_cal_enu_la1,oraclexbel@lru --eviction-rule enu \
  --adaptive-file scripts/run/policy_artifacts_sweep_v1.json --tokens 24,96 --prompts 30,5 --repeats 1,2 \
  --prompt-file prompts/workload_v2.jsonl --prompt-split test > $o.log 2>&1 || echo "FAILED rc=$?"
echo "=== END $(date)"
echo ALL_HELDOUT614_DONE
