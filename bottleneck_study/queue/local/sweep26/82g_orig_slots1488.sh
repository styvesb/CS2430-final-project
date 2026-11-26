source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Cache size sweep, original configuration (LRU, host fixes off): demand and default MLP prefetch (1488 slots).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/orig_slots1488 --slots 1488 --page-slots 744 --gpu-memory-utilization 0.9 --eviction-rule lru --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp
