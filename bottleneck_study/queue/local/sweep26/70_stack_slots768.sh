source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Full stack at 768 slots on all ten prompts: demand, next-pass eviction head, default prefetch, rate-limited prefetch (with and without gate), both heads, exact oracle.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/stack_slots768 --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,next_ridge,new_mlp,new_mlp:16:0.85:1,new_mlp:16:0.85:1::200,dual:16:0.85:1,dual:16:0.85:1::200,oraclex
