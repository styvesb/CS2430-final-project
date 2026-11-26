B=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z
[ -f $B/step34_loaded_space/smoke_slots8/complete.json ] || { echo "smoke test did not pass; not running"; exit 3; }
source $B/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Prefetch budget 1..16 per layer with timelines only (--repeats 0): latency for these budgets is in step32_original_tradeoff.
$PY $B/step34_loaded_space/capacity_experiment.py --out $B/step34_loaded_space/budget_slots512 --slots 512 --eviction-rule lru --tokens 96 --repeats 0 --prompts 10 --timeline 10 --modes demand,new_mlp:1,new_mlp:2,new_mlp:4,new_mlp:8,new_mlp:12,new_mlp:16,oracle:1,oracle:2,oracle:4,oracle:8,oracle:12,oracle:16
