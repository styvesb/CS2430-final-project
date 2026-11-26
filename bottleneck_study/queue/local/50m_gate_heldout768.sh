source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Saturation gate (prefetch only after a pass with at least 200 loads) on the 12 held-out prompts at 768 slots: does it
# remove the loss on the one low-load prompt without costing the others? Rate-limited MLP with and without the gate, and both heads with it.
$PY $B/step24_prefetch/capacity_experiment.py --out $B/step24_prefetch/gate_heldout_slots768 --prompt-file prompts/workload_v2.jsonl --prompt-split test --slots 768 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --tokens 96 --repeats 1 --prompts 12 --modes demand,new_mlp:16:0.85:1,new_mlp:16:0.85:1::200,dual:16:0.85:1::200
