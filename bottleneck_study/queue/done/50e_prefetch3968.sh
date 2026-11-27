source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Same question at 3,968 slots.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/fast_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,oracle,oraclex,new_mlp:16:0,new_mlp:24:-0.85
