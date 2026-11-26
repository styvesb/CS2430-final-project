B=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z
source $B/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
$PY $B/step34_loaded_space/capacity_experiment.py --out $B/step34_loaded_space/smoke_slots8 --slots 8 --eviction-rule lru --tokens 24 --repeats 1 --prompts 1 --timeline 1 --modes demand,new_mlp,oracle
