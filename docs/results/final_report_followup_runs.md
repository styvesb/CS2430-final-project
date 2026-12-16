# Follow-up runs for the final report (Dec 15, 2026)

Author: Andrew. Status: written on Dec 15 as a proposal, then updated with the team's answers (Section 6). On Dec 16 the
results were added to the report (`reports/final/`, appendix "Follow-Up Checks"); the edits of Section 4 that fit the
six-page body were made, the rest is in that appendix.

**Summary.** I reran the draft's main live comparisons on the team branch and added runs that fill gaps in the comparison:
a warm cache, the host-path fixes, more held-out prompts at 96 tokens, draft top-8 at the blank table cells, a per-layer
LRU baseline, the no-draft control with a warm cache, and the next-pass ridge head. Every draft number I re-measured
reproduces within 0.003. The new runs do not change the ranking of the policies. They do show where each approach wins
and why, they change one sentence about the no-draft control, and they add one caveat about per-layer LRU.

The aim is a polished and insightful comparison, not a stronger claim for our policy. Three of the findings below are
less favourable to our policy than the draft's wording, and I recommend including them.

All numbers are **live, measured** on one L40S (g6e.4xlarge), batch 1, greedy, Qwen3-30B-A3B with the EAGLE-3 draft
(gamma 2), using the team's code unchanged. Ratios are latency ratios with 95% bootstrap intervals; below 1.00 is faster.
Cache sizes: 4% = 246 slots, 10% = 614, 16% = 983 (of 6,144 experts).

## 1. Why these runs

Each run answers a question a careful reader of the draft could ask.

| # | Question | Gap in the draft | Run |
|---|---|---|---|
| A | Do the ratios hold when all policies share one session? | "Ours" was measured in a later session and compared through each session's default (Limitations, "Evidence") | Paired cold sessions, four policies |
| B | Do the gains survive a warm cache? | Scope is cold caches only | Cache kept across requests, benchmark and held-out prompts |
| C | Are the gains an artifact of a slow host path? | About 0.2 s of host cost per request remains | Same sweep with `--group-fastpath --async-remap` |
| D | How firm are the 96-token results? | Five prompts x 2, wide intervals | 30 held-out prompts at 96 tokens |
| E | What does draft top-8 + LRU do at 6-14%? | Four blank cells in the main table, including 10% | Draft top-8 + LRU at 6, 10, 12, 14% |
| F | Is one global LRU pool a fair default? | The baseline's pool layout is not examined | Per-layer LRU pools at equal memory |
| G | Does the no-draft control still give nothing with a warm cache? | The control was run cold only | No-draft control added to the warm held-out sessions |
| H | How far does a simple next-pass head get? | Future work names next-pass prediction; no live number | `next_ridge` used for eviction |

38 sessions in total, about 19 GPU-hours, roughly $57.

## 2. What the comparison says now

One paragraph per approach, with the evidence in Section 3.

* **Default (one global LRU pool).** A warm cache does not help it: latency changes by less than 1% when the cache is
  kept across requests. What LRU happens to keep from the previous request is not what the next one needs.
* **Per-layer LRU.** Partitioning the cache by layer protects decode and ruins prefill. After the first token it is 24%
  faster than global LRU at 10% and 10% faster at 16%. Time to first token rises from 2.3 s to 8.5 s and 5.9 s, because a
  prompt needs many experts of one layer at once. Over a whole 24-token request it is 38-43% slower than global LRU.
* **Draft top-8 + LRU.** Prefetching the draft's top 8 under LRU helps by 3-11% between 4% and 12% of experts resident, then
  becomes a 4% regression at 14%, with 9% more copies. Prefetching without a good eviction rule evicts experts that were
  about to be used. This is the cleanest illustration of the draft's title.
* **ENU only (no draft).** Still the largest single step: 11%, 25% and 3% faster than the default at 4%, 10% and 16%.
* **Admission + ENU.** Adds 1-4% over ENU in every setting and never changes the number of copies. Its benefit is
  timing, moving copies off the critical path, not avoiding them.
* **Learned eviction with draft inputs (ours).** Adds 1-6% over admission + ENU cold and 2-10% warm, by removing 2-12% of
  the copies. The advantage is largest with a warm cache and the host fixes on.
* **Learned eviction without draft inputs (control).** Gives nothing cold, as the draft says. With a warm cache it gives
  2% at 10% and 3% at 16%. The draft inputs are worth a further 2-4% in both cache states.
* **Next-pass ridge head for eviction.** A linear head on draft states, with no prefetching, is 1.5%, 3.4% and 3.3%
  faster than ENU. The learned eviction alone is 1.3%, 4.0% and 4.8% faster than admission + ENU. So most of the
  eviction gain at 4% and 10% is available from a much simpler model.
* **SPICE-style and Oracle + Belady.** Not rerun. SPICE-style stays replay-only (Section 5).

## 3. Runs and results

### A. Paired same-session run

**What.** All four policies in one session per cache size: 10 benchmark prompts x 3 repetitions, 24 tokens, cold cache,
modes interleaved. This is the draft's main-sweep protocol.

**Result.** Draft value, then the rerun.

| Ratio | 4% | 10% | 16% |
|---|---|---|---|
| ENU only / default | 0.890 -> 0.889 [0.882, 0.896] | 0.756 -> 0.755 [0.741, 0.771] | 0.971 -> 0.970 [0.947, 0.992] |
| Admission + ENU / default | 0.872 -> 0.869 [0.861, 0.878] | 0.743 -> 0.742 [0.728, 0.759] | 0.959 -> 0.957 [0.933, 0.981] |
| Ours / default | 0.858 -> 0.857 [0.847, 0.869] | 0.712 -> 0.713 [0.695, 0.733] | 0.912 -> 0.911 [0.892, 0.931] |
| Ours / ENU only | 0.964 -> 0.965 [0.958, 0.972] | 0.943 -> 0.943 [0.929, 0.955] | 0.939 -> 0.940 [0.923, 0.951] |
| Admission + ENU / ENU only | 0.980 -> 0.978 [0.974, 0.983] | 0.983 -> 0.983 [0.978, 0.988] | 0.987 -> 0.987 [0.983, 0.992] |
| Ours / admission + ENU | 0.987 [0.983, 0.990] | 0.960 [0.949, 0.969] | 0.952 [0.937, 0.963] |

Mean latency (default / ENU / admission + ENU / ours): 10.83 / 9.62 / 9.41 / 9.29 s at 4%, 10.84 / 8.19 / 8.05 / 7.73 s
at 10%, 7.34 / 7.12 / 7.03 / 6.69 s at 16%. Repetition CV is at most 0.15%. Session-to-session drift is about 0.003.

**For the report.** Pro: the "measured in a later session" limitation can be dropped for these three sizes, and the
cross-session marks on "Ours / ENU" can go. Con: only 3 of the 11 sizes are paired. Recommendation: one sentence in
Limitations; no table changes needed.

### B. Warm cache

**What.** `--warm` keeps the cache across the requests of one policy's sequence. The first request of each sequence is
cold and is excluded. Two prompt sets: the 10 benchmark prompts x 3 (27 warm requests per policy) and the 30 held-out
test prompts x 1 (29 warm requests per policy).

**Why.** A server does not empty its expert cache between requests, so "cold caches" is the first scope limit a reader
will question.

**Result.**

| Ratio | Prompts | 4% | 10% | 16% |
|---|---|---|---|---|
| Ours / default | benchmark | 0.850 [0.841, 0.860] | 0.691 [0.675, 0.708] | 0.860 [0.841, 0.878] |
| Ours / default | held-out | 0.816 [0.811, 0.822] | 0.635 [0.624, 0.646] | 0.809 [0.799, 0.818] |
| ENU only / default | benchmark | 0.892 [0.886, 0.898] | 0.753 [0.741, 0.767] | 0.948 [0.926, 0.972] |
| ENU only / default | held-out | 0.863 [0.854, 0.872] | 0.695 [0.678, 0.711] | 0.893 [0.874, 0.912] |
| Ours / ENU only | benchmark | 0.953 [0.944, 0.962] | 0.916 [0.899, 0.931] | 0.907 [0.887, 0.923] |
| Ours / ENU only | held-out | 0.946 [0.938, 0.953] | 0.913 [0.901, 0.925] | 0.906 [0.892, 0.920] |

Warm against cold for the same policy (benchmark prompts, cross-session): the default changes by less than 1%; ENU is
1.004, 0.993 and 0.970 of its cold latency; ours is 0.992, 0.964 and 0.936.

**Insight.** Keeping the cache only pays off if the eviction rule keeps the right experts. LRU gains nothing from it,
ENU gains a little at 16%, and the learned eviction gains the most.

**For the report.** Pro: answers the main scope limitation with held-out data, and the policy ordering is unchanged.
Con: policies run one after another in warm mode, not interleaved, and held-out has one repetition. Recommendation:
include as a short robustness paragraph with one table, together with run G.

### C. Host-path fixes

**What.** The main-sweep protocol with `--group-fastpath --async-remap`. `--plan-fast` is left out because the admission
code (`residency/adaptive.py`) does not use it.

**Why.** The draft says about 0.2 s of host cost per request remains. If the policy gains depended on a slow host path,
they would shrink when that path gets faster.

**Result.** Every policy is 7-11% faster with identical copy counts. Default: 10.11 / 10.11 / 6.64 s. Ours: 8.59 / 6.97 /
5.95 s.

| Ratio | 4% | 10% | 16% |
|---|---|---|---|
| Ours / default, cold | 0.849 [0.840, 0.861] | 0.690 [0.671, 0.712] | 0.896 [0.876, 0.917] |
| Ours / ENU only, cold | 0.967 [0.961, 0.973] | 0.939 [0.923, 0.951] | 0.931 [0.912, 0.943] |
| Ours / default, warm | 0.841 [0.832, 0.851] | 0.667 [0.650, 0.686] | 0.838 [0.818, 0.857] |
| Ours / ENU only, warm | 0.955 [0.946, 0.963] | 0.911 [0.893, 0.927] | 0.895 [0.874, 0.913] |

**Insight.** The gains come from fewer and better-timed copies, not from host overhead. They are slightly larger when
the host path is faster, probably because copies are then a larger share of the remaining time.

**For the report.** Pro: shows the conclusions do not depend on our implementation's overhead. Con: these flags are not
used in any draft table, so absolute latencies differ and could confuse. Recommendation: one sentence in the host-cost
discussion; the table belongs in the appendix at most.

### D. 96 tokens on 30 held-out prompts

**What.** 30 held-out test prompts x 1 repetition at 96 tokens, cold, four policies. The draft uses 5 prompts x 2.

**Result.**

| Ratio | 4% | 10% | 16% |
|---|---|---|---|
| Ours / default, draft (5 prompts) | 0.785 [0.769, 0.799] | 0.574 [0.516, 0.605] | 0.855 [0.831, 0.906] |
| Ours / default, my rerun on the same 5 prompts | 0.785 [0.771, 0.798] | 0.573 [0.515, 0.604] | 0.856 [0.832, 0.907] |
| Ours / default, 30 prompts | 0.790 [0.785, 0.795] | 0.594 [0.582, 0.604] | 0.833 [0.823, 0.843] |
| ENU only / default, 30 prompts | 0.835 [0.828, 0.842] | 0.651 [0.633, 0.666] | 0.917 [0.902, 0.931] |
| Ours / ENU only, 30 prompts | 0.946 [0.939, 0.953] | 0.913 [0.902, 0.924] | 0.908 [0.897, 0.921] |

**For the report.** Pro: intervals three to four times narrower, and the statement that gains do not fade with longer
outputs still holds. Con: one repetition per prompt, and the 10% point moves from 0.574 to 0.594, which is slightly less
favourable (inside the draft's interval). Recommendation: replace the three 96-token rows of the held-out table.

### E. Draft top-8 + LRU at 6-14%

**What.** `new_ridge@lru` against the default in one session per size, main-sweep protocol.

**Result.**

| Cache | Slots | Default (s) | Draft top-8 / default | Copies vs default |
|---|---|---|---|---|
| 6% | 369 | 10.83 | 0.946 [0.927, 0.964] | 0.973 |
| 10% | 614 | 10.83 | 0.890 [0.868, 0.911] | 0.908 |
| 12% | 737 | 10.36 | 0.903 [0.879, 0.930] | 0.924 |
| 14% | 860 | 7.75 | 1.039 [1.006, 1.072] | 1.091 |

The defaults match the draft's main table (10.83, 10.82, 10.25, 7.75 s). The values fit between the draft's 0.973 at 4%,
0.918 at 8% and 0.985 at 16%.

**Insight.** At 14% the default's latency has just dropped from 10.4 s to 7.8 s, so the cache is nearly large enough.
There, fixed-budget prefetching under LRU displaces experts that are still needed, and it costs more than it saves.

**For the report.** Pro: completes the main table, and the 14% regression supports "evict first, prefetch selectively"
with a measured example. Con: these sessions are separate from the main sweep. The head is the one behind the draft's
column (same sha256, Section 6). Recommendation: fill the four cells.

### F. Per-layer LRU baseline

**What.** 48 pages via `--page-slots` gives one pool per layer; the default mode is then per-layer LRU. Compared with a
single pool of the same total size on the same prompts: 624 slots (13 per layer) and 960 slots (20 per layer). Three
policies per session (default, ENU only, ours), main-sweep protocol.

**Why.** Per-layer expert caches are a common design in offloading systems (Mixtral-offloading keeps an LRU cache of k
experts per layer; worth citing after checking the paper). Without this run a reader cannot tell whether one global LRU
pool is a weak default.

**Result.** Seconds.

| Cache and policy | Whole request | First token | After first token |
|---|---|---|---|
| 10% (624): per-layer LRU | 14.92 | 8.47 | 6.45 |
| 10%: default, one pool | 10.81 | 2.28 | 8.53 |
| 10%: ENU only, one pool | 8.13 | 2.28 | 5.84 |
| 10%: ours, one pool | 7.67 | 2.29 | 5.39 |
| 16% (960): per-layer LRU | 10.49 | 5.93 | 4.56 |
| 16%: default, one pool | 7.36 | 2.28 | 5.07 |
| 16%: ENU only, one pool | 7.19 | 2.29 | 4.90 |
| 16%: ours, one pool | 6.75 | 2.29 | 4.46 |

| Per-layer LRU against | 10% | 16% |
|---|---|---|
| Default, whole request | 1.380 [1.096, 1.709] | 1.426 [1.172, 1.718] |
| Default, after first token | 0.757 [0.742, 0.772] | 0.899 [0.885, 0.912] |
| ENU only, after first token | 1.105 [1.087, 1.124] | 0.931 [0.909, 0.954] |
| Ours, after first token | 1.199 [1.172, 1.225] | 1.022 [0.996, 1.049] |

Inside per-layer pools, ENU and our policy are within 1% of per-layer LRU: 13-20 slots leave almost no eviction choice.
A third per-layer session at 1,008 slots (21 per layer) shows the same pattern (10.15 s whole, 4.46 s after the first
token).

**Insight.** Pool layout matters as much as the policy. A per-layer pool guarantees every layer some resident experts,
which is what decode needs, but it cannot lend slots to a layer that needs many experts at once, which is what prefill
needs. One global pool with a good eviction rule gets both. At about 16%, per-layer LRU's decode time matches ours.

**For the report.** Pro: justifies the baseline, adds a comparison readers will expect, and is an honest caveat. Con:
the comparison is across sessions (same prompts, drift about 0.003), benchmark prompts and 24 tokens only, and it cannot
be run at 4% (5 slots per layer is below the 8 a layer needs). Prefill weighs heavily in a 24-token request, so the
whole-request penalty would be smaller for long outputs; I have not measured that. Recommendation: a short paragraph and
a small table, and a sentence in Limitations.

Note: a single pool above 992 slots cannot start (the fused MoE kernel needs fewer than 1,024 padded experts), which is
why the 16% pair uses 960 slots. The failed 1,008-slot single-pool session is kept with its `failure.json`.

### G. No-draft control with a warm cache

**What.** The warm held-out sessions of run B repeated with the no-draft control (`+lrnnd`) as a fifth policy, using the
flags of `scripts/run/live_learned_run.sh`. A cold check at 10% came first.

**Why.** The draft's attribution claim is that the same eviction model trained without draft inputs gives no gain. That
was tested cold. Run B showed the learned eviction's gain growing with a warm cache, and without the control we could
not say whether the draft was the reason.

**Result.**

| Ratio (warm, held-out) | 4% | 10% | 16% |
|---|---|---|---|
| No-draft control / admission + ENU | 0.997 [0.994, 1.001] | 0.979 [0.971, 0.988] | 0.968 [0.957, 0.980] |
| Ours / admission + ENU | 0.977 [0.972, 0.982] | 0.939 [0.930, 0.949] | 0.929 [0.918, 0.942] |
| No-draft control / ours | 1.020 [1.016, 1.025] | 1.043 [1.036, 1.049] | 1.042 [1.036, 1.048] |
| Copies, no-draft control / admission + ENU | 0.992 | 0.968 | 0.950 |

Cold check at 10%: 9,327.2 copies per request (Table 7: 9,327) and 0.686 [0.670, 0.701] of the default's latency, the
same as admission + ENU. The four other policies reproduce run B within 0.6% in latency with identical copy counts.
Our policy is faster than the control on all 29 prompts at every size.

**Insight.** There are two separate sources of value. The learned eviction model itself helps only when cache state
carries over between requests (0% cold, 2-3% warm at 10-16%). The draft inputs add 2-4% on top in both states. The
extra warm-cache gain in run B comes from the model, not from the draft.

**For the report.** Pro: makes the attribution claim precise and shows the draft's contribution is stable. Con: the
sentence "the same eviction model trained without draft inputs gives no gain" must be qualified in the abstract,
findings and Section 3.6. Recommendation: required if run B goes in; otherwise add "with cold caches" to that sentence.

### H. Next-pass ridge head for eviction

**What.** `next_ridge` with `--eviction-rule enu_next`: a ridge head predicts the next pass from draft states, and its
scores are used for eviction only, with no prefetching. Main-sweep protocol, with and without the host fixes.

**Why.** The draft's future work says better next-pass prediction from the draft is the most promising direction. The
code already has this mode, and a live number makes that paragraph concrete.

**Result.**

| Ratio | 4% | 10% | 16% |
|---|---|---|---|
| Next-pass head / ENU only | 0.985 [0.980, 0.990] | 0.966 [0.953, 0.975] | 0.967 [0.955, 0.975] |
| Next-pass head / ENU only, host fixes | 0.983 [0.978, 0.988] | 0.961 [0.947, 0.971] | 0.961 [0.948, 0.970] |
| Next-pass head / default | 0.876 [0.867, 0.886] | 0.729 [0.711, 0.749] | 0.937 [0.916, 0.957] |
| For comparison: ours / admission + ENU (run A) | 0.987 | 0.960 | 0.952 |

Copies against ENU: 0.980, 0.956, 0.955.

**Insight.** A linear head matches the learned eviction's own contribution at 4%, gets most of it at 10% and about two
thirds at 16%. Much of the eviction gain is in the draft's signal about the next pass, not in the model class.

**For the report.** Pro: adds a simple-versus-learned comparison and supports the future-work paragraph with a
measurement. Con: one more policy to explain, benchmark prompts only, and the two ratios have different reference
policies, so the comparison is indirect. The head was trained on the training split only (Section 6). Recommendation:
optional; one sentence in Section 5.

## 4. Suggested edits to the draft

1. **Abstract, findings, Section 3.6.** Qualify the no-draft sentence: no gain with cold caches; 2-3% at 10-16% with a
   warm cache; the draft adds 2-4% in both (run G).
2. **Limitations, Scope.** Replace "cold caches" with the warm-cache result (runs B and G).
3. **Limitations, Evidence.** Replace "measured in a later session" with the paired check (run A).
4. **Main table.** Fill the draft top-8 column at 6, 10, 12 and 14% (run E).
5. **Baselines or discussion.** Add the per-layer LRU comparison and its decode-only caveat (run F).
6. **Held-out table.** Use the 30-prompt 96-token rows (run D).
7. **Section 5 (optional).** Cite the next-pass head result (run H) and the host-fix result (run C).

## 5. SPICE comparison

No new SPICE numbers yet. The SPICE-style comparison in the draft is a replay on the validation split at 1, 2, 4, 8, 16,
32 and 48%. The code is in `baselines/spice/`. The step-12,000 checkpoint (`best.pt`, sha256 `fb387a8a...`) and its
validation predictions (`spice_predictions_validation_v2.npz`, `dfb08e90...`) are in the GitHub release
`spice-rebuild-v2`:

```bash
gh release download spice-rebuild-v2 -D experiments/spice_rebuild_v2
cd experiments/spice_rebuild_v2 && sha256sum -c hashes.txt --ignore-missing
```

| Option | Needs | Pro | Con |
|---|---|---|---|
| Replay at 6, 10, 12, 14% | The predictions file; CPU only | The replay table gains a 10% column, where the live result is best | Replay still overstates gains and does not charge SPICE's compute |
| Replay on the held-out test split | Checkpoint, one GPU pass to collect target states for test prompts | Removes "validation only", where SPICE's settings were also chosen | More work; unlikely to change the ranking |
| Live SPICE | New code: `capacity_experiment.py` has no SPICE mode | The only way to a measured comparison | Implementation work, not a run; out of scope before submission |
| Leave as is | Nothing | The draft already states it is a replay-only reimplementation | No 10% point |

Recommendation: do the first option, and the second if GPU time allows (Section 6 has the commands).

## 6. Team answers and next runs

**Status, Dec 16: all five next runs below are done, on two machines, and are in the report** (appendix "Follow-Up
Checks", tables generated by `reports/final/make_followup_tables.py`).

* The g6e.8xlarge reproduced the 10% paired session with identical copies and tokens (ours/default 0.712 against 0.713).
* Replay at 6/10/12/14% (validation) and on the test split: the ranking is unchanged and ours is lowest in every column.
  SPICE-style + ENU is slower than ENU alone even when its predictor memory is not charged.
* Per-layer LRU at 96 tokens (30 held-out prompts): 0.841 [0.802, 0.882] of the default at 624 slots and
  1.028 [0.989, 1.070] at 960; ours is 30% and 19% faster than per-layer LRU.
* All 71 test prompts, six policies per session: ours/default 0.829 / 0.667 / 0.875 at 4 / 10 / 16%, within about 0.01
  of the 30-prompt table. The no-draft control is within 1% of admission + ENU.
* Steps 4 and 5 were run on both machines: identical copies and tokens, every ratio within 0.003.
  Analysis: `followup_20261215/analysis_chain5.txt`; script: `followup_20261215/followup5_run.sh`.

Answers received on Dec 15:

* **Draft top-8 head: confirmed.** The main-sweep sessions record
  `experiments/vpr_prediction_scaling_20261106_v2/1463/ridge_best.npz` with sha256 `bfd1ce7527a1...`. All four of my run E
  sessions record the same file and the same hash (`bfd1ce7527a16ca9...`).
* **Next-pass head: training split only.** The head and its combiner were fitted on the 1,463 training requests of the
  merged dataset (train 1,463 / validation 75 / test 75), with the ridge strength chosen on validation
  (`docs/results/bottleneck_study.md`). Run H used `bottleneck_20261123T011513Z/step14_next_pass/next_pass_head.npz`,
  sha256 `8c86e28f...`.
* **SPICE files:** in the release `spice-rebuild-v2` (Section 5).
* **Learned-eviction heads:** in the release `learned-eviction-v1` (`heads_fold0-3.npz`); see the deviation note in
  Section 7.

Still open: which runs go in. My suggestion is A, B, D, E, F and G in the paper, C and H as single sentences.

A second machine (g6e.8xlarge, one L40S) is available. Suggested runs, in order:

1. **Calibration (about 20 minutes).** Repeat the 10% session of run A and compare with mine. Copies per request are
   deterministic and must match exactly: 13,578.3 (default), 9,725.6 (ENU), 9,735.3 (admission + ENU), 9,159.7 (ours).
   The default should be near 10.84 s and ours / default near 0.713. If latency differs, use only same-machine,
   same-session ratios from that machine.
2. **SPICE replay at 6, 10, 12 and 14% (CPU only).** The other rows of the replay table need the same four sizes from
   `baselines.policy.replay --suite final`, or the new columns will hold SPICE alone.

   ```bash
   .venv/bin/python -m baselines.spice.capacity_replay \
     --spice-predictions experiments/spice_rebuild_v2/spice_predictions_validation_v2.npz \
     --output experiments/spice_rebuild_v2/replay_trained_validation_fine_v1 \
     --capacities 369,614,737,860 --workers 24
   ```
3. **SPICE on the held-out test split.** Collect target states (`baselines.spice.collect_states`; 7 minutes of GPU and
   36 GB of disk in `spice_1_export_and_collection.md`), predict with `baselines.spice.predict --split test` and
   `best.pt`, then `baselines.spice.capacity_replay --split test`. Our own rows need the same split.
4. **Per-layer LRU at 96 tokens (about 2 hours).** Tests the untested point in run F, that the whole-request penalty
   shrinks for long outputs. 30 held-out prompts at 624 and 960 slots: one per-layer session (`--page-slots 13` and
   `20`, default only) and one single-pool session (default, ENU only, ours) per size, all on the same machine.
5. **The full test split, cold, 24 tokens (about 3.5 hours).** `--prompts 71` with default, ENU only, draft top-8,
   admission + ENU, ours and the no-draft control in one session per size, so the held-out table rests on all 71
   prompts.

Rules for that machine: keep the thread settings of the run scripts (`OPENBLAS_NUM_THREADS=4` and the others), and do not
run CPU replays while a timed session is running (`final_sweep.md`: concurrent CPU work inflates host-bound timings by up
to 2x). Durations for items 4 and 5 are estimates from my session times; I have no timing for items 2 and 3 beyond the
7-minute collection.

Not suggested: a live SPICE mode or batched serving (both need new code), and repeating the main sweep at the other
eight sizes (about 7 hours for numbers that already reproduce).

## 7. Method and deviations from the team protocol

Code: `feature/verify-pass-residency` at `f0e7b57`, vLLM fork at `af786d5`, `benchmarks/capacity_experiment.py` unchanged
(sha256 `8ccc3317...`), `scripts/run/policy_artifacts_sweep_v1.json` (sha256 `64334d25...`). Statistics as in
`benchmarks/sweep_analysis_final.py`: repetitions averaged per prompt, ratio of sums over prompts, bootstrap over prompts
with 10,000 resamples from `default_rng(2430)`, percentiles 2.5 and 97.5.

Checks: every session passed the harness's completion check; zero token mismatches across policies and repetitions in
every session; tokens identical across the sessions compared with each other; a cold held-out check at 10% reproduced the
team's copies per request exactly (9,376.1 and 8,790.4); the 12 CPU tests pass.

Deviations:

* **Learned-eviction heads.** `heads_fold{0..3}.npz` were regenerated because I did not find the release; they are in
  `learned-eviction-v1`, so regenerating was unnecessary. Behaviour matches the team's exactly on the check session
  (identical copies per request), so no result is affected.
* **96 tokens.** 30 prompts x 1 repetition, not 5 x 2.
* **Warm cache.** Policies run in sequence, not interleaved; the first request of each sequence is excluded.
* **Host fixes.** `--group-fastpath --async-remap` without `--plan-fast`.
* **Per-layer sessions.** `--page-slots` without the `--kv-cache-memory-bytes` setting of the paged runs; three policies;
  cross-session comparison.
* **No-draft control.** One repetition and a warm cache, where the team's control was cold with two.
* **No `--timeline 5`** in any session.
* **Skipped.** A per-layer pair at 6% (8 slots per layer) was dropped for time.

## 8. Files and commands

Every ratio in this document can be read in `docs/results/followup_20261215/`: `analysis_v2.txt` and
`analysis_nodraft.txt` (analysis outputs), the analysis scripts, and the run scripts with the exact commands. The
paths inside those files are relative to `experiments/`.

Raw data (`measured.jsonl`, logs, configs; about 50 MB) is not in git. It is on the project instance under
`~/cs2430-final/experiments/` (a separate worktree at `f0e7b57`; the working files of `~/cs2430-project` are
unchanged), and I have a copy.

| Path | Contents |
|---|---|
| `paired_final_v1/slots{246,614,983}/` | Run A |
| `gate_heldout614_v2/` | Cold held-out check at 10% |
| `followup_v1/warm_bench/`, `warm_heldout/` | Run B |
| `followup_v1/fixes/`, `warm_fixes/` | Run C |
| `followup_v1/tok96/` | Run D |
| `followup_v1/top8/` | Run E |
| `followup_v1/perlayer/`, `flat_equal/` | Run F |
| `followup_v1/nodraft_check/`, `warm_heldout_nodraft/` | Run G |
| `followup_v1/next/`, `next_fixes/` | Run H |
| `followup_v1/analysis_v2.txt`, `analysis_nodraft.txt` | Every ratio in this document |
| `followup_v1/make_analysis.sh`, `analyze_followup.py`, `perlayer_xs.py` | Regenerate `analysis_v2.txt` byte for byte |
| `paired_final_run.sh`, `followup_run.sh`, `followup2_run.sh`, `followup3_run.sh`, `followup4_run.sh` | Exact commands |

Every session is one call of the team's harness, run from the repository root:

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=runtime/vllm:benchmarks:.
FOUR=demand@lru,demand@enu,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn
LRN="--learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-horizon 4 --learned-gpu"
BENCH="--tokens 24 --repeats 3 --prompts 10"
HELD="--prompt-file prompts/workload_v2.jsonl --prompt-split test --repeats 1 --prompts 30"
run() { .venv-residency/bin/python -u benchmarks/capacity_experiment.py --slots $1 --out $2 \
          --adaptive-file scripts/run/policy_artifacts_sweep_v1.json "${@:3}"; }

run 614 OUT --eviction-rule enu --modes $FOUR $LRN $BENCH                                  # A  paired, cold
run 614 OUT --eviction-rule enu --modes $FOUR $LRN $BENCH --warm                           # B  warm, benchmark
run 614 OUT --eviction-rule enu --modes $FOUR $LRN --tokens 24 $HELD --warm                # B  warm, held-out
run 614 OUT --eviction-rule enu --modes $FOUR $LRN $BENCH --group-fastpath --async-remap   # C  host fixes (add --warm)
run 614 OUT --eviction-rule enu --modes $FOUR $LRN --tokens 96 $HELD                       # D  96 tokens
run 614 OUT --eviction-rule enu --modes demand@lru,new_ridge@lru $BENCH                    # E  draft top-8
run 624 OUT --eviction-rule enu --modes demand@lru,demand@enu,new_resid@resid_cal_enu_la1+lrn $LRN $BENCH --page-slots 13   # F
run 614 OUT --eviction-rule enu --modes $FOUR,new_resid@resid_cal_enu_la1+lrnnd $LRN \
    --learned-dir-nodraft experiments/draft_evict_v1/learned_v1_dist_nodraft --tokens 24 $HELD --warm                      # G
run 614 OUT --eviction-rule enu_next --modes demand@lru,demand,next_ridge --next-head-gpu $BENCH                           # H
```

## 9. Limits of these runs

* One GPU, one model and draft, batch 1, 24 and 96 tokens, as in the draft.
* Warm-cache runs keep the cache across requests of one policy on one prompt order (rotated per repetition); they are
  not a multi-tenant serving test.
* Runs E, F and H use the 10 benchmark prompts only.
* Run F compares sessions, not interleaved modes.
* Only 4%, 10% and 16% were covered for most runs; the draft's other eight sizes were not repeated.
