source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck4; cd $T; export PYTHONPATH=$T
echo "== flags off: decision fingerprints (must equal step 3)"
$PY $B/step3_prototype/control_plane_bench_v2.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/equivalence_flags_off.json 8,64,256,1024,2048 fixed:40
echo "== enu_next through the async CUDA backend versus the array reference"
DEVICE=cuda $PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/next_check.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/next_check_async_768.json 768 3
DEVICE=cuda $PY /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/next_check.py /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/next_check_async_512.json 512 2
echo "== real-weight transfer correctness (flags off)"
$PY -m residency.async_transfer_correctness --checkpoint models/qwen3-target --output-dir /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step15_next_runtime/async_transfer_correctness_next_code
