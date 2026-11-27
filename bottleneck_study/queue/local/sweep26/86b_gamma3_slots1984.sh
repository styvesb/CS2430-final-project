source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Speculation depth 3 at 1984 slots (demand, all fixes); the two-token check is relaxed at runtime in the runner only.
export VPR_RELAX_SPECULATION_CHECK=1
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/gamma3_slots1984 --slots 1984 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --plan-fast --gamma 3 --tokens 96 --repeats 1 --prompts 10 --modes demand
