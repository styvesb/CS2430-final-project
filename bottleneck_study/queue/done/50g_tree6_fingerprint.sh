source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Flags off: decision fingerprints of the planning prototype worktree (must equal step 3). CPU only.
O=$B/step24_prefetch/tree6_checks
$PY $B/step3_prototype/control_plane_bench_v2.py $O/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40 > $O/fingerprints.log 2>&1
# CPU unit tests again with the complete output kept (the first run kept only the last lines, which missed the summary).
/home/ubuntu/cs2430-project/.venv/bin/python -m unittest discover -s tests > $O/cpu_tests_flags_off.log 2>&1; echo "unittest rc=$?" >> $O/cpu_tests_flags_off.log
# The scheduler gained the rate limit and the combiner after the first check; repeat the planning equivalence check on the final code.
$PY $B/step24_prefetch/plan_check.py $O/plan_check_final.json $B/step17_budget/budget_slots768/oracle_references/tokens96 2 > $O/plan_check_final.log 2>&1; echo "plan_check rc=$?" >> $O/plan_check_final.log
git diff --ignore-submodules=all -- residency > $B/step24_prefetch/tree6_cumulative.patch
