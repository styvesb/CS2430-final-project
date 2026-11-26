source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/next_slots768 --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --modes demand,next_ridge,new_mlp,oracle --tokens 24,96 --repeats 1,1 --prompts 10,10
