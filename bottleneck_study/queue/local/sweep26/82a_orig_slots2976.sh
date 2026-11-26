source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Cache size sweep, original configuration (LRU, host fixes off): demand and default MLP prefetch (2976 slots).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/orig_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule lru --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp
