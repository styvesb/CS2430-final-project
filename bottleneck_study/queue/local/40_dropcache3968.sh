source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Second test of the slow-regime cause: same run as 36_diag3968_u92, but the file page cache (the checkpoint just read,
# ~46 GB) is dropped once the model is on the GPU, so the host has free memory and kswapd has no reason to wake the
# compaction thread. Kernel settings unchanged; drop_caches only discards clean cached file pages.
O=$B/step19_slowregime; mkdir -p $O; TAG=dropcache_40
snap() { { echo "== $1 $(date -u +%FT%TZ) free_MB $(free -m | awk 'NR==2{print $4}')"; ps -o comm,time -p 123 | tail -1; grep -E "compact_|pgmigrate" /proc/vmstat; } >> $O/kcompactd_$TAG.txt; }
snap before
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,utilization.memory,power.draw --format=csv,noheader -lms 500 > $O/gpu_$TAG.csv 2>&1 &
G=$!
vmstat -t 1 > $O/vmstat_$TAG.log 2>&1 &
V=$!
( until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 42000 ]; do sleep 1; done; snap loaded; sync; echo 1 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null; snap dropped ) &
D=$!
export VPR_MEMLOG=$O/memlog_$TAG.jsonl
$PY $B/step12_combined/capacity_experiment.py --out $O/${TAG}_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --modes demand --tokens 96 --repeats 1 --prompts 10
rc=$?
kill $G $V $D 2>/dev/null; snap after
exit $rc
