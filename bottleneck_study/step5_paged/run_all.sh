#!/usr/bin/env bash
# Paged slot pool on the real model; sequential, one model startup per config.
for v in $(env | grep -E '^(VLLM_|VPR_|CS2430_)' | cut -d= -f1); do unset "$v"; done
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 VPR_TRACE_EXECUTION=0
PY=/home/ubuntu/cs2430-project/.venv-residency/bin/python
O=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step5_paged
T=/home/ubuntu/cs2430-bottleneck
run() { label=$1; shift; echo "START $label $(date -u +%FT%TZ)" >> $O/sequence.log
  ( cd $T && PYTHONPATH=$T $PY $O/capacity_experiment.py --out $O/$label "$@" > $O/$label.log 2>&1 ); echo "END $label rc=$? $(date -u +%FT%TZ)" >> $O/sequence.log; }
run paged_3x992 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9
run paged_2x992 --slots 1984 --page-slots 992 --gpu-memory-utilization 0.9
echo "ALL DONE $(date -u +%FT%TZ)" >> $O/sequence.log
