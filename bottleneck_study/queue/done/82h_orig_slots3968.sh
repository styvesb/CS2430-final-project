source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Cache size sweep, original configuration (LRU, host fixes off): demand and default MLP prefetch (3968 slots).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/orig_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule lru --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp
