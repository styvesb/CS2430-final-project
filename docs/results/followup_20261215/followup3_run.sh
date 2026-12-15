#!/bin/bash
# Third follow-up chain (2026-12-15), started when chain 2 ends. No session starts after its cut-off
# (all GPU work must be finished by 17:00 UTC = noon local). Every session writes a new directory.
# Reason: the single-pool session with 1008 slots cannot start (vLLM kernel: padded_num_experts must be < 1024),
# so the 16% per-layer comparison is repeated at 960 slots, where both layouts run with exactly equal memory.
#   perlayer    one pool per layer (48 pages of 20 slots; the default then is per-layer LRU)
#   flat_equal  the usual single pool with 960 slots
set -u
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
PY=.venv-residency/bin/python
ART=scripts/run/policy_artifacts_sweep_v1.json
OUT=experiments/followup_v1
THREE=demand@lru,demand@enu,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
BENCH="--tokens 24 --repeats 3 --prompts 10"
while tmux has-session -t =chain2 2>/dev/null; do sleep 20; done
echo "=== CHAIN 3 START $(date -u)"
run() {  # cutoff(HHMM UTC) group slots args...
  local cut=$1 g=$2 s=$3; shift 3
  local o=$OUT/$g/slots$s
  mkdir -p $OUT/$g
  if [ -e "$o" ]; then echo "SKIP $o exists"; return; fi
  if [ "$(date -u +%Y%m%d%H%M)" -gt "20261215$cut" ]; then echo "SKIP $g slots=$s: past cut-off $cut UTC"; return; fi
  echo "=== SESSION $g slots=$s $(date -u)"
  $PY -u benchmarks/capacity_experiment.py --slots $s --out $o --adaptive-file $ART --eviction-rule enu "$@" > $o.log 2>&1 || echo "FAILED $g slots=$s rc=$?"
  echo "=== END $g slots=$s $(date -u)"
}
run 1630 perlayer   960 --modes $THREE $LRN $BENCH --page-slots 20
run 1632 flat_equal 960 --modes $THREE $LRN $BENCH
echo ALL_FOLLOWUP3_SESSIONS_DONE
