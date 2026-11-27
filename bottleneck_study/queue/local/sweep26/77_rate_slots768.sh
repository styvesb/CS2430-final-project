source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Prefetch rate sweep (1, 2, 3, 4, 8 per layer step, unlimited) at probability >= 0.7, and the exact oracle at rates 1, 2, 4, unlimited.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/rate_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp:16:0.85:1,new_mlp:16:0.85:2,new_mlp:16:0.85:3,new_mlp:16:0.85:4,new_mlp:16:0.85:8,new_mlp:16:0.85,oraclex:32:0.5:1,oraclex:32:0.5:2,oraclex:32:0.5:4,oraclex
