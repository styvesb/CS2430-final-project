source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/lru_slots512 --slots 512 --eviction-rule lru --group-fastpath --async-remap --modes demand,oracle --tokens 24,96 --repeats 1,1 --prompts 10,10
