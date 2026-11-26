source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Next-pass head evaluated on the GPU (768 slots): does it remove the head s host cost per pass? Compare with step26_sweeps/stack_slots768.
$PY $B/step28_headcost/capacity_experiment.py --out $B/step28_headcost/headgpu_slots768 --slots 768  --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --next-head-gpu --tokens 96 --repeats 1 --prompts 10 --modes demand,next_ridge,dual:16:0.85:1::200
