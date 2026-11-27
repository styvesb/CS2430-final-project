#!/usr/bin/env bash
# Takes over when loop6.sh has exited (its cutoff was 18:00 UTC). Runs queued job scripts one at a time, lowest name
# first. No new job starts after the cutoff.
Q=/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue
CUTOFF=$(date -u -d '2026-11-26 02:30:00' +%s)
while pgrep -f "queue/loop6.sh" > /dev/null; do sleep 10; done
echo "LOOP7 $(date -u +%FT%TZ)" >> $Q/sequence.log
while true; do
  [ -e $Q/STOP ] && break
  if [ $(date -u +%s) -ge $CUTOFF ]; then echo "CUTOFF $(date -u +%FT%TZ)" >> $Q/sequence.log; break; fi
  job=$(ls $Q/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$job" ]; then sleep 15; continue; fi
  name=$(basename $job .sh); mv $job $Q/running/$name.sh
  echo "START $name $(date -u +%FT%TZ)" >> $Q/sequence.log
  bash $Q/running/$name.sh > $Q/logs/$name.log 2>&1; rc=$?
  mv $Q/running/$name.sh $Q/done/$name.sh
  echo "END $name rc=$rc $(date -u +%FT%TZ)" >> $Q/sequence.log
done
