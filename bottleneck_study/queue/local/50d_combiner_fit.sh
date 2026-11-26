source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# CPU only: precision and recall of the MLP head on experts not used recently (the ones prefetch has to load),
# and a logistic combiner of the head's score with the use rate the scheduler already tracks.
D=experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz
[ -e $D ] || D=/home/ubuntu/cs2430-project/$D
$PY $B/step25_combiner/train_prefetch_combiner.py $D experiments/vpr_prediction_scaling_20261106_v2/1463/mlp_best.npz $B/step25_combiner > $B/step25_combiner/train_prefetch_combiner.log 2>&1
