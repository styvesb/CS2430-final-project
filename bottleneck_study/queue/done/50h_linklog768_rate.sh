source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Link timeline for the rate-limited prefetch modes at 768 slots (after the victim rule): where is the link still idle?
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/link_rate_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 3 --linklog 3 --modes demand,oraclex,oraclex:32:0.5:1,new_mlp:16:0.85:1,new_mlp:16:0.85:1:8
