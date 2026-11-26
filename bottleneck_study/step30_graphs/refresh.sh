#!/usr/bin/env bash
# Pull the runs made after the pivot (no traces, no weights), then rebuild the request table and the figure table.
set -e
cd "$(dirname "$0")/.."
HST=${VPR_HOST:?set VPR_HOST=ubuntu@<public DNS of the instance>}
R="${HST}:/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z"
for d in step28_headcost step29_bothoracle; do
  rsync -a --exclude oracle_references --exclude '*.npz' --exclude __pycache__ -e "ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=$HOME/.ssh/cm-cs2430-fixed" "$R/$d/" $d/ < /dev/null
done
rsync -a -e "ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=$HOME/.ssh/cm-cs2430-fixed" "$R/queue/sequence.log" queue/sequence.log < /dev/null
python3 step30_graphs/collect.py . step30_graphs/all_requests.csv
python3 step30_graphs/build_data.py .
python3 step19_slowregime/regime_scan.py . | grep -E "step29|mlpgpu|measured requests"
tail -4 queue/sequence.log
