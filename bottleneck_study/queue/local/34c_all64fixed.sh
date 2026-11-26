source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Rerun of 20_all64 (which died with "Reader metadata bound reached") on the worktree with reader back-pressure.
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step17_budget/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step12_combined/all_slots64_fixed --slots 64 --eviction-rule enu --group-fastpath --async-remap --modes demand,new_mlp,oracle --tokens 96 --repeats 1 --prompts 5
