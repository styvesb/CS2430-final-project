source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Both heads evaluated on the GPU (2976 slots): how much of the prefetch modes' latency is the MLP head's CPU scoring? Compare with step26_sweeps/stack_slots2976 (both on the CPU) and step28_headcost/headgpu_slots2976 (next-pass head on the GPU).
$PY $B/step28_headcost/capacity_experiment.py --out $B/step28_headcost/mlpgpu_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --next-head-gpu --mlp-head-gpu --tokens 96 --repeats 1 --prompts 10 --modes demand,new_mlp,new_mlp:16:0.85:1::200,dual:16:0.85:1::200
