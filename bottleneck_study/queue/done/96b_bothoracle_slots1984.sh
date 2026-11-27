source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck7; cd $T; export PYTHONPATH=$T
# Ceiling for the both-heads design at 1984 slots: exact oracle for prefetch and for the next pass (eviction), separately and
# together, and the opt-in eviction change that reads the current-pass scores (+g), for the oracle and for both heads.
$PY $B/step29_bothoracle/capacity_experiment.py --out $B/step29_bothoracle/both_slots1984 --slots 1984 --page-slots 992 --gpu-memory-utilization 0.9 --eviction-rule enu_next --group-fastpath --async-remap --plan-fast --next-head-gpu --mlp-head-gpu --tokens 96 --repeats 1 --prompts 10 --modes demand,oraclexn:0,oraclexn:32:0.5:1,oraclexn+g:32:0.5:1,dual+g:16:0.85:1::200,dual:16:0.85:1::200,oraclex:32:0.5:1
