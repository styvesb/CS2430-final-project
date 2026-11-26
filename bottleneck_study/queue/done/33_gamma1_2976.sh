source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step16_gamma/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step16_gamma/gamma1_slots2976 --eviction-rule enu --group-fastpath --async-remap --modes demand --tokens 96 --repeats 1 --prompts 6 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --gamma 1
