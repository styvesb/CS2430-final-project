#!/bin/bash
# Fine capacity sweep around the peak of the main sweep (Dec 11). New directories only; never overwrites.
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
MODES=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,oraclexbel@lru
session() {
  local s=$1 o=experiments/sweep_fine_v1/slots$1
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  echo "=== SESSION slots=$s $(date)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --modes $MODES --eviction-rule enu --adaptive-file $ART \
     --tokens 24 --repeats 3 --prompts 10 > $o.log 2>&1 || echo "FAILED slots=$s rc=$?"
  echo "=== END slots=$s $(date)"
}
mkdir -p experiments/sweep_fine_v1
session 614
session 737
session 369
session 860
echo ALL_FINE_SESSIONS_DONE
