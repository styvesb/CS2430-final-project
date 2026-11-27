source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Where does the PCIe link sit idle? Per-load and per-layer GPU-side timeline (CUDA timing events) for demand, the
# next-pass head (eviction only), oracle prefetch and MLP prefetch (budget 2 and 8) at 768 slots, all fixes on.
$PY $B/step20_linkidle/capacity_experiment.py --out $B/step20_linkidle/link_slots768 --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --tokens 96 --repeats 1 --modes demand,next_ridge,oracle,new_mlp:2,new_mlp --prompts 4 --linklog 3
