source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Cache size sweep, all fixes: demand, next-pass eviction head, default prefetch, gated rate-limited prefetch, both heads (3968 slots).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/stack_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,next_ridge,new_mlp,new_mlp:16:0.85:1::200,dual:16:0.85:1::200
