source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
# Ceiling of current-pass prefetch: an oracle allowed 12 or 16 experts per layer (a pass needs 16.3 on average), and the MLP at budget 1.
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step17_budget/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step17_budget/budget_slots768_wide --slots 768 --eviction-rule enu --group-fastpath --async-remap --modes demand,oracle:12,oracle:16,new_mlp:1 --tokens 96 --repeats 1 --prompts 10
