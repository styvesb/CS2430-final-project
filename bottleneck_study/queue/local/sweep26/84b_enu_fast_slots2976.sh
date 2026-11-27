source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Ladder at 2,976 slots: eviction rule + group fast path.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/enu_fast_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --tokens 96 --repeats 1 --prompts 10 --modes demand
