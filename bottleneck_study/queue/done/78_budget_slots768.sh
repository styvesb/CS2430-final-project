source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Per-layer prefetch budget sweep (1 to 16) with cheap planning, MLP head and oracle ranking.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/budget_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp:1,new_mlp:2,new_mlp:4,new_mlp:8,new_mlp:12,new_mlp:16,oracle:1,oracle:2,oracle:4,oracle:8,oracle:12,oracle:16
