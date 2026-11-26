source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Both simple heads together at 768 slots: MLP head for rate-limited prefetch, next-pass ridge head for eviction.
# Compared in one run with each alone and with neither (expected-next-use eviction, host fixes, cheap planning throughout).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/dual_slots768 --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 8 --modes demand,next_ridge,new_mlp:16:0.85:1,dual:16:0.85:1
