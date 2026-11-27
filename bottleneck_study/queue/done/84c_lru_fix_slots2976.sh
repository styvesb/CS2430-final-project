source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Ladder at 2,976 slots: host fixes without the eviction rule.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/lru_fix_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule lru --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand
