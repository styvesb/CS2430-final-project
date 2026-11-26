source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Prefetch lookahead of 1 layers (default 4): rate-limited prefetch and the default budget of 8.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/lookahead1_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --lookahead 1 --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp:16:0.85:1,new_mlp
