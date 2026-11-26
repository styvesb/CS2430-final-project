source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/anatomy_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/fastremap_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --prompts 3 --group-fastpath --async-remap
