source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Ladder: host fixes without the eviction rule (LRU).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/lru_fix_slots768 --slots 768 --eviction-rule lru --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand
