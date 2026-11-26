source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Final checks of the planning prototype worktree as it stands after all changes (flags off unless stated).
O=$B/step24_prefetch/tree6_final_checks; mkdir -p $O
$PY $B/step3_prototype/control_plane_bench_v2.py $O/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40 > $O/fingerprints.log 2>&1
$PY $B/step24_prefetch/plan_check.py $O/plan_check.json $B/step17_budget/budget_slots768/oracle_references/tokens96 2 > $O/plan_check.log 2>&1; echo "plan_check rc=$?" >> $O/plan_check.log
/home/ubuntu/cs2430-project/.venv/bin/python -m unittest discover -s tests > $O/cpu_tests_flags_off.log 2>&1; echo "unittest rc=$?" >> $O/cpu_tests_flags_off.log
$PY -m residency.async_transfer_correctness --checkpoint models/qwen3-target --output-dir $O/async_transfer_correctness > $O/async_transfer_correctness.log 2>&1; echo "transfer correctness rc=$?" >> $O/async_transfer_correctness.log
git diff --ignore-submodules=all -- residency > $B/step24_prefetch/tree6_cumulative.patch
