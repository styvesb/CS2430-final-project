source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step17_budget/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step17_budget/budget_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --modes demand,new_mlp:2,new_mlp:4,new_mlp,oracle:2,oracle:4,oracle --tokens 96 --repeats 1 --prompts 10
