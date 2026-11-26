source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Held-out check (12 test-split prompts, 768 slots) of rate-limited prefetch, alone and together with the next-pass head,
# against the default budget of 8, the budget of 2 and the exact oracle.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/heldout_dual_slots768 --prompt-file prompts/workload_v2.jsonl --prompt-split test --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 12 --modes demand,new_mlp,new_mlp:2,new_mlp:16:0.85:1,next_ridge,dual:16:0.85:1,oraclex
