source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck2; cd $T; export PYTHONPATH=$T
echo "== rule off: decision fingerprints (must equal step 3)"
$PY $B/step3_prototype/control_plane_bench_v2.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step10_eviction/equivalence_enu_code_rule_off.json 8,64,256,1024,2048 fixed:40
echo "== rule on, async CUDA backend, versus array simulation"
RANKINGS=$B/step7_offline/head_rankings_val_test.npz DEVICE=cuda $PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step10_eviction/enu_check.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step10_eviction/enu_check_async_768.json 768 0.9 3
echo "== rule on, paged pool: invariants only (its load comparison is against per-page LRU, so a difference is expected)"
VPR_EVICTION_RULE=enu $PY $B/step5_paged/paged_check.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step10_eviction/paged_enu_invariants_2x992.json 2 992 150
echo "== real-weight transfer correctness, rule off"
$PY -m residency.async_transfer_correctness --checkpoint models/qwen3-target --output-dir /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step10_eviction/async_transfer_correctness_enu_code
