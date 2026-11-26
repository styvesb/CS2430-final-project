source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Use-rate decay 0.95 of the expected-next-use eviction rule (0.9 is the setting used elsewhere).
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/decay0.95_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --plan-fast --eviction-decay 0.95 --tokens 96 --repeats 1 --prompts 10 --modes demand
