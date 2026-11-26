source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Ladder: eviction rule + asynchronous index copy only.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/enu_async_slots768 --slots 768 --eviction-rule enu --async-remap --tokens 96 --repeats 1 --prompts 10 --modes demand
