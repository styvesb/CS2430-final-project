source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Checks of the planning prototype worktree (CPU only): default behaviour unchanged, fast planning decision-identical, unit tests.
O=$B/step24_prefetch; mkdir -p $O/tree6_checks
{ echo "== flags off: decision fingerprints (must equal step 3)"
$PY $B/step3_prototype/control_plane_bench_v2.py $O/tree6_checks/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40
echo "== fast planning versus original planning (same admissions, same counters)"
$PY $O/plan_check.py $O/tree6_checks/plan_check.json $B/step17_budget/budget_slots768/oracle_references/tokens96 2; echo "plan_check rc=$?"
echo "== CPU unit tests, flags off"
/home/ubuntu/cs2430-project/.venv/bin/python -m unittest discover -s tests 2>&1 | tail -6
} > $O/tree6_checks/checks.log 2>&1
git diff --ignore-submodules=all -- residency > $O/tree6_cumulative.patch
grep -q "ALL IDENTICAL" $O/tree6_checks/checks.log
