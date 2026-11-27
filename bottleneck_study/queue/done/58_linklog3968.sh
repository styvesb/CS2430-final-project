source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Link and layer timeline at 3,968 slots (non-transfer time is half of latency there).
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step20_linkidle/link_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand --prompts 4 --linklog 4
