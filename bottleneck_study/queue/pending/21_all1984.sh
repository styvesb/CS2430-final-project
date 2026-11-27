source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step12_combined/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step12_combined/all_slots1984 --slots 1984 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --modes demand,new_mlp,oracle --tokens 24,96 --repeats 1,1 --prompts 10,10
