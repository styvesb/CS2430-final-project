source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
# Top of the capacity curve on this card: 4 pages x 992 slots = 37.4 GB of experts (65% of the model). May not fit; a failure here is informative too.
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step12_combined/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step12_combined/all_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --modes demand --tokens 24,96 --repeats 1,1 --prompts 10,10
