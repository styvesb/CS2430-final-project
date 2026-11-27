source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
$PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step13_heldout/capacity_experiment.py --out /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step13_heldout/base_slots2976 --prompt-file prompts/workload_v2.jsonl --prompt-split test --modes demand,new_mlp,oracle --tokens 96 --repeats 1 --prompts 12 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9
