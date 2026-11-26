source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Original configuration (LRU, host fixes off) at 768 slots: demand and default MLP prefetch.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/orig_slots768 --slots 768 --eviction-rule lru --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp
