source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck5; cd $T; export PYTHONPATH=$T
# Test of the slow-regime cause: same run as 36_diag3968_u92, with proactive kernel memory compaction switched off
# for the duration of the job (vm.compaction_proactiveness 20 -> 0, restored on exit; not persistent).
O=$B/step19_slowregime; mkdir -p $O; TAG=nocompact_39
OLD=$(cat /proc/sys/vm/compaction_proactiveness)
restore() { sudo -n sysctl -q -w vm.compaction_proactiveness=$OLD; kill $G $V 2>/dev/null; snap after; }
snap() { { echo "== $1 $(date -u +%FT%TZ) proactiveness $(cat /proc/sys/vm/compaction_proactiveness)"; ps -o comm,time -p 123 | tail -1; grep -E "compact_|pgmigrate" /proc/vmstat; } >> $O/kcompactd_$TAG.txt; }
trap restore EXIT
sudo -n sysctl -q -w vm.compaction_proactiveness=0
snap before
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,utilization.memory,power.draw --format=csv,noheader -lms 500 > $O/gpu_$TAG.csv 2>&1 &
G=$!
vmstat -t 1 > $O/vmstat_$TAG.log 2>&1 &
V=$!
export VPR_MEMLOG=$O/memlog_$TAG.jsonl
$PY $B/step12_combined/capacity_experiment.py --out $O/${TAG}_slots3968 --slots 3968 --page-slots 992 --gpu-memory-utilization 0.92 --eviction-rule enu --group-fastpath --async-remap --modes demand --tokens 96 --repeats 1 --prompts 10
