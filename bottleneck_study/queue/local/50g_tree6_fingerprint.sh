source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# Flags off: decision fingerprints of the planning prototype worktree (must equal step 3). CPU only.
O=$B/step24_prefetch/tree6_checks
$PY $B/step3_prototype/control_plane_bench_v2.py $O/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40 > $O/fingerprints.log 2>&1
