source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Prefetch probability threshold sweep (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1) at one prefetch per layer step.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/threshold_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp:16:2.944:1,new_mlp:16:2.197:1,new_mlp:16:1.386:1,new_mlp:16:0.85:1,new_mlp:16:0.405:1,new_mlp:16:0:1,new_mlp:16:-0.847:1,new_mlp:16:-2.197:1
