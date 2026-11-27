source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
$PY $B/step5_paged/capacity_experiment.py --out $B/step6_midband/slots768 --slots 768 --modes demand,old_ridge,new_ridge,new_mlp,oracle --tokens 24,96 --repeats 1,1 --prompts 10,10
