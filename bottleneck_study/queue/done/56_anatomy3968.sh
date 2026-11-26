source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Host cost per expert load at 3,968 slots with all fixes: per-function timers and cProfile (step11 runner, wrappers only).
$PY $B/step11_fastpath/anatomy_experiment.py --out $B/step22_hostload/anatomy_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --modes demand --prompts 2
