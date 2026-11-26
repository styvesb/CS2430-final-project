source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck3; cd $T; export PYTHONPATH=$T
echo "== flags off: decision fingerprints and host cost"
$PY $B/step3_prototype/control_plane_bench_v2.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40
echo "== group fast path on: decision fingerprints (must be identical) and host cost"
VPR_GROUP_FASTPATH=1 $PY $B/step3_prototype/control_plane_bench_v2.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/equivalence_fastpath_on.json 8,64,256,1024,2048 fixed:40
echo "== group fast path on, paged pool, versus per-page LRU simulation"
VPR_GROUP_FASTPATH=1 $PY $B/step5_paged/paged_check.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/paged_check_fastpath_3x992.json 3 992 150
echo "== real-weight transfer correctness (flags off)"
$PY -m residency.async_transfer_correctness --checkpoint models/qwen3-target --output-dir /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step11_fastpath/async_transfer_correctness_fastpath_code
