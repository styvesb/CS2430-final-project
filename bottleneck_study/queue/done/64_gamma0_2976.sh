source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# No speculation, demand mode, 2,976 slots.
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step21_gamma/gamma0_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand --prompts 10 --gamma 0
