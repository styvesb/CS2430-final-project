source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# 768 slots (link saturated, ~0.65 ms idle between layers). Exact oracle as the ceiling, with and without a limit of one
# prefetch per layer step; MLP: budget 2 (best so far), probability >= 0.9 unlimited, and rate-limited prefetch of the most
# probable non-resident experts (probability >= 0.7 at 1 and 2 per step, >= 0.5 at 1 per step, and with the use-rate combiner).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/rate_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 6 --modes demand,oracle,oraclex,oraclex:32:0.5:1,new_mlp:2,new_mlp:16:2.2,new_mlp:16:0.85:1,new_mlp:16:0.85:2,new_mlp:16:0:1,new_mlp+h:16:0.85:1
