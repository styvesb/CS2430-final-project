B=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z
[ -f $B/step34_loaded_space/smoke_slots8/complete.json ] || { echo "smoke test did not pass; not running"; exit 3; }
source $B/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
$PY $B/step34_loaded_space/capacity_experiment.py --out $B/step34_loaded_space/planfast_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule lru --tokens 96 --repeats 0 --prompts 10 --timeline 10 --modes demand,new_mlp,oracle --plan-fast
