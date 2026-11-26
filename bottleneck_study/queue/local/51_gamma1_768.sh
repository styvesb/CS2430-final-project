source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Speculation depth 1 (demand mode, all fixes, 768 slots). The fork's two-token check is relaxed at runtime in the runner
# process only (VPR_RELAX_SPECULATION_CHECK); no file of the vLLM fork is modified.
export VPR_RELAX_SPECULATION_CHECK=1
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step21_gamma/gamma1_slots768 --slots 768 --eviction-rule enu --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand --prompts 10 --gamma 1
