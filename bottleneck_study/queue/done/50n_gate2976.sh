source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# The same rate-limited MLP setting at 2,976 slots, where prefetch cannot help: with the gate it should cost nothing.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/gate_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp:16:0.85:1,new_mlp:16:0.85:1::200
