source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Link timeline at 2,976 slots, where prefetch is a loss even with the oracle.
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step20_linkidle/link_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand,oracle,new_mlp --prompts 4 --linklog 3
