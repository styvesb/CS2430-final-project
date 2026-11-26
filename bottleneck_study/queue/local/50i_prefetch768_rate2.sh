source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Rate-limited prefetch at 768 slots, second iteration: prefetches no longer take the slot of an expert the layer that
# just ran is still reading (the copy had to wait for that kernel), and an optional burst of 8 loads at the start of a pass.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/rate2_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 6 --modes demand,oraclex,oraclex:32:0.5:1,oraclex:32:0.5:1:8,new_mlp:16:0.85:1,new_mlp:16:0.85:1:8,new_mlp:16:0:1:8,new_mlp:16:0.85:2:8
