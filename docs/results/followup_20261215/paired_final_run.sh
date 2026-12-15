#!/bin/bash
# Item 1: same-session paired run of the four key policies on the ten benchmark prompts.
# Same protocol as scripts/run/sweep_main_run.sh and sweep_final_run.sh on the team branch
# (24 tokens, 3 repetitions, modes interleaved per prompt, flat pools), but with ENU only,
# admission + ENU and the final policy in ONE session per size, so their ratios are paired.
# Run from the root of a checkout of feature/verify-pass-residency with .venv-residency.
# Each session writes a new directory and is skipped if that directory exists.
set -u
# runtime/vllm comes first so the borrowed interpreter imports THIS checkout's fork (af786d5), not the old tree's.
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/paired_final_v1
MODES=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
R="--tokens 24 --repeats 3 --prompts 10"
mkdir -p $OUT
for s in 614 246 983; do          # 10%, 4%, 16% of experts; headline size first
  o=$OUT/slots$s
  if [ -e "$o" ]; then echo "SKIP $o exists"; continue; fi
  echo "=== SESSION slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --modes $MODES --eviction-rule enu \
      --adaptive-file $ART $LRN $R > $o.log 2>&1 || echo "FAILED slots=$s rc=$?"
  echo "=== END slots=$s $(date -u)"
done
echo ALL_PAIRED_SESSIONS_DONE
