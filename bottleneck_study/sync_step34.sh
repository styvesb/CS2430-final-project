#!/usr/bin/env bash
# Pull finished step34 runs from the instance (light: rsync of completed folders only), then rebuild the page data.
# usage: sync_step34.sh        (needs the SSH master connection)
cd "$(dirname "$0")"
H=${VPR_HOST:?set VPR_HOST=ubuntu@<public DNS of the instance>}
R=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z
S="ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=$HOME/.ssh/cm-cs2430-fixed"
done_runs=$($S $H "cd $R/step34_loaded_space && ls -d */complete.json | cut -d/ -f1; tail -2 $R/queue/sequence.log >&2; date -u +%T >&2" < /dev/null)
for run in $done_runs; do
  [ -f step34_loaded_space/$run/complete.json ] && continue
  rsync -a -e "$S" --exclude oracle_references $H:$R/step34_loaded_space/$run step34_loaded_space/ && echo "synced $run"
done
python3 step30_graphs/collect.py . step35_loaded_page/all_requests.csv | tail -1
python3 step34_loaded_space/analyze_timeline.py step35_loaded_page step34_loaded_space/loaded_slots* | cut -c1-250
for kind in budget planfast ridge; do
  ls -d step34_loaded_space/${kind}_slots* > /dev/null 2>&1 && python3 step34_loaded_space/analyze_timeline.py step35_loaded_page/$kind step34_loaded_space/${kind}_slots* | cut -c1-250
done
python3 step35_loaded_page/build.py . | head -1
