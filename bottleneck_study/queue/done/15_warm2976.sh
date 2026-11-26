source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step9_warm/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step9_warm/warm_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --warm --modes demand,new_mlp --tokens 96 --repeats 2 --prompts 10
