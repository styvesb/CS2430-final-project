source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Diagnostic rerun of 34b_all3968 (which alternated between a fast and a slow regime, +60 ms per pass) with side logs:
# GPU memory/utilisation at 2 Hz, host vmstat at 1 Hz, PyTorch allocator state per request. gpu_memory_utilization 0.92.
O=$B/step19_slowregime; mkdir -p $O
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,utilization.memory,power.draw --format=csv,noheader -lms 500 > $O/gpu_u92.csv 2>&1 &
G=$!
vmstat -t 1 > $O/vmstat_u92.log 2>&1 &
V=$!
export VPR_MEMLOG=$O/memlog_u92.jsonl
$PY $B/step12_combined/capacity_experiment.py --out $O/diag_slots3968_u92 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --modes demand --tokens 96 --repeats 1 --prompts 10
rc=$?
kill $G $V
exit $rc
