#!/bin/bash
# Regenerates analysis_v2.txt. Run from the experiments/ directory:  bash followup_v1/make_analysis.sh > followup_v1/analysis_v2.txt
# Ratios and intervals follow benchmarks/sweep_analysis_final.py (ratio of summed per-prompt mean latency, prompt-level
# bootstrap, 10,000 resamples, one index matrix from default_rng(2430), percentiles 2.5/97.5).
PY=${PY:-python3}; A=followup_v1/analyze_followup.py; F=followup_v1; P=paired_final_v1
h() { echo; echo "################ $*"; }
h "PAIRED, COLD (benchmark prompts x3, 24 tokens) -- the report's setting, all four policies in one session"
$PY $A $P/slots{246,614,983}
h "WARM CACHE, benchmark prompts (warm rows only; 'cold session' = paired session above)"
$PY $A $F/warm_bench/slots{246,614,983} --warm-only --cold $P/slots{246,614,983}
h "WARM CACHE, 30 held-out test prompts, 24 tokens (warm rows only)"
$PY $A $F/warm_heldout/slots{246,614,983} --warm-only
h "COLD CHECK on the same 30 held-out prompts at 614 slots (reproduces the team's held-out row)"
$PY $A gate_heldout614_v2
h "HOST FIXES ON (--group-fastpath --async-remap), cold, benchmark prompts ('cold session' = paired session without fixes)"
$PY $A $F/fixes/slots{246,614,983} --cold $P/slots{246,614,983}
h "WARM CACHE + HOST FIXES, benchmark prompts (warm rows only; 'cold session' = cold session with fixes)"
$PY $A $F/warm_fixes/slots{246,614,983} --warm-only --cold $F/fixes/slots{246,614,983}
h "96 TOKENS, 30 held-out test prompts, cold, 1 repetition"
$PY $A $F/tok96/slots{246,614,983}
h "NEXT-PASS RIDGE HEAD for eviction (--eviction-rule enu_next; here 'ENU' is plain demand = ENU fallback), cold, benchmark"
$PY $A $F/next/slots{246,614,983}
h "NEXT-PASS RIDGE HEAD with host fixes"
$PY $A $F/next_fixes/slots{246,614,983}
h "DRAFT TOP-8 + LRU at 6/10/12/14%, cold, benchmark"
$PY $A $F/top8/slots{369,614,737,860}
h "SINGLE POOL sessions used as equal-memory counterparts of the per-layer sessions"
$PY $A $F/flat_equal/slots{624,960}
h "PER-LAYER POOLS (--page-slots 13/20/21 = 48 pages; default = per-layer LRU) vs the single pool"
h "  624 and 960: exactly equal memory.  1008: the single pool cannot start above 992 slots (vLLM kernel limit,"
h "  see flat_equal/slots1008/failure.json), so it is compared with the paired 983-slot session (2.5% fewer slots)."
$PY followup_v1/perlayer_xs.py $F/perlayer/slots624 $F/flat_equal/slots624 $F/perlayer/slots960 $F/flat_equal/slots960 $F/perlayer/slots1008 $P/slots983
