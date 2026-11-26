source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Prefetch at 2,976 slots with cheap planning: budget-8 oracle and MLP as before, an oracle that prefetches exactly the
# needed non-resident experts (ceiling), and the MLP with a probability threshold instead of a fixed budget (0.5, 0.3, 0.15).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/fast_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,oracle,oraclex,new_mlp,new_mlp:16:0,new_mlp:24:-0.85,new_mlp:32:-1.73
