source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Speculation depth 3 (demand mode, all fixes, 2,976 slots); runtime-only relaxation of the fork's two-token check.
export VPR_RELAX_SPECULATION_CHECK=1
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step21_gamma/gamma3_slots2976 --slots 2976 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand --prompts 10 --gamma 3
