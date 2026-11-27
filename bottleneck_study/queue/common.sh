# Shared environment for queued GPU jobs (prototype worktree, same settings as the earlier runs).
for v in $(env | grep -E '^(VLLM_|VPR_|CS2430_)' | cut -d= -f1); do unset "$v"; done
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 VPR_TRACE_EXECUTION=0
PY=/home/ubuntu/cs2430-project/.venv-residency/bin/python
B=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z
T=/home/ubuntu/cs2430-bottleneck
cd $T; export PYTHONPATH=$T
