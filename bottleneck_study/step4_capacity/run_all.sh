#!/usr/bin/env bash
# Sequential capacity experiments; each config is independent and logged. One model startup per config.
for v in $(env | grep -E '^(VLLM_|VPR_|CS2430_)' | cut -d= -f1); do unset "$v"; done
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 VPR_TRACE_EXECUTION=0
PY=/home/ubuntu/cs2430-project/.venv-residency/bin/python
run() { label=$1; tree=$2; shift 2; echo "START $label $(date -u +%FT%TZ)" >> /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/sequence.log
  ( cd $tree && PYTHONPATH=$tree $PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/$label "$@" > /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/$label.log 2>&1 ); echo "END $label rc=$? $(date -u +%FT%TZ)" >> /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/sequence.log; }
run proto_slots992  /home/ubuntu/cs2430-bottleneck --slots 992
run proto_slots768  /home/ubuntu/cs2430-bottleneck --slots 768
run proto_slots64   /home/ubuntu/cs2430-bottleneck --slots 64
run orig_slots64    /home/ubuntu/cs2430-project    --slots 64 --modes demand
echo "ALL DONE $(date -u +%FT%TZ)" >> /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step4_capacity/sequence.log
