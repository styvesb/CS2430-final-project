source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
set -e
T=/home/ubuntu/cs2430-bottleneck7; cd $T; export PYTHONPATH=$T
# Rerun of the midterm benchmark (the team's own script and protocol: six policies, ten prompts, 24 output tokens, three
# repetitions, 64 then 8 slots) on prototype worktree 7 with every prototype flag off. Compare with experiments/vpr_system_20261106_v2.
R=$B/step33_midterm_repro/prototype_flags_off
mkdir -p $B/step33_midterm_repro
$PY -m residency.system_benchmark --output-dir $R --prepare
# Same override the midterm run used: without it the script stops after 7,200 s, before the 8-slot matrix is complete.
echo '{"resource_limit_disabled": true, "reason": "Reproducibility rerun of the midterm benchmark at 64 and 8 slots; GPU time covered by the standing budget authorization of 2026-11-23", "correctness_gates_unchanged": true}' > $R/resource_policy_override.json
$PY -m residency.system_benchmark --output-dir $R --slots 64
$PY -m residency.system_benchmark --output-dir $R --slots 8
