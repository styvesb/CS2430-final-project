# Bottleneck analysis of the expert-residency runtime (22–23 Nov 2026)

> **Where things are.** The final runner and analysis scripts are in `benchmarks/`
> (`capacity_experiment.py` from step 34, `analyze_timeline.py`, `latency_model.py`, `time_budget.py`,
> `summarize_runs.py`). Step folders (`stepN_*`), job scripts, per-step patches and run outputs named
> below are experiment data kept outside Git (on the instance and in `bottleneck_study/` locally).
> The runtime prototypes are in `residency/`, off by default.

Everything here was produced on one g6e.4xlarge (L40S 48 GB, PCIe Gen4 x8) with the Qwen3-30B-A3B target and the
EAGLE-3 draft, from commit 600cea3 of `feature/verify-pass-residency`. Code changes are prototypes that live only in
separate worktrees on the instance (`~/cs2430-bottleneck`, `-bottleneck2`, `-bottleneck3`, `-bottleneck4`, `-bottleneck5`, `-bottleneck6`); each step
folder holds the cumulative patch. Nothing is committed or pushed. All prototypes are off by default and the default
behaviour was checked to be decision-identical to the original code.

Unless noted, numbers are for the ten benchmark prompts, cold cache before each request, 96 output tokens
(48 verification passes + prefill), and every request reproduced the reference token IDs.

## What limits the system

One model fits every measured request (`latency_model.py`, `latency_model.log`):

    request latency = 0.70 ms x expert loads + per-pass cost x passes

* 0.70 ms is the raw PCIe time for one 9.44 MB expert (`step2_microbench/link_bench.json`: 13.4 GB/s). The link is
  Gen4 x8 (`nvidia-smi` reports width 8 of 16), so this is a hardware floor on this instance type.
* The per-pass cost was 87 ms with the original host path and is 38 ms with the group fast path and the
  asynchronous index copy (R2 = 1.000, median error 0.1% over 70 demand requests at 512–992 slots).
* Out of sample: the coefficients fitted on the ten benchmark prompts predict the twelve held-out prompts at 768 slots
  to 0.1% on the mean (median error 32 ms on 17.7 s requests). At larger capacity the non-transfer cost per pass
  grows: +6 ms at 1,984 slots, +16 ms at 2,976, +26 ms at 3,968 (host work per load is no longer hidden behind
  the link).
* In demand mode nothing overlaps: a layer's experts are only known after the previous layer ran, so the layer waits
  for its loads and the link idles while it computes.

So latency is set almost entirely by how many experts are loaded. At 768 slots the transfer share is ~90%, at
2,976 slots still ~59%, at 3,968 slots 48%.

## What each change bought (96 tokens, mean latency)

| slots (pool GiB) | original | + eviction rule (ENU) | + host fixes | + next-pass head for eviction |
|---|---|---|---|---|
| 512 (4.5) | 33.3 s (LRU, with host fixes) | – | 23.2 s | 22.5 s |
| 768 (6.8) | 30.4 s | 22.6 s | 19.8 s | 19.0 s |
| 992 (8.7) | 21.1 s (5 prompts) | 20.6 s | 17.3 s | 16.7 s |
| 1,984 (17.5, paged pool) | 13.4 s (5 prompts) | – | 10.4 s | – |
| 2,976 (26.2, paged pool) | 9.3 s (5 prompts) | – | 7.6 s | – |
| 3,968 (34.9, paged pool) | – | – | 6.7 s (see host stalls below) | – |

At 768 slots, adding rate-limited prefetch with the MLP head to the next-pass eviction head brings the same
configuration to 0.909 of the "+ host fixes" column (17.45 s against 19.21 s on eight prompts; second-round section
below).

Capacity dominates everything else: 64 slots 35.6 s, 2 x 992 13.4 s, 3 x 992 9.3 s on the original host path
(`step4_capacity`, `step5_paged`). The fused MoE kernel accepts at most 1,023 experts per call; the paged pool
(`VPR_EXPERT_PAGE_SLOTS`) removes that cap by giving each layer range its own page.

## Findings about the predictor

1. **Current-pass prediction has a ceiling of the per-pass compute time** (38 ms, ~10% at 768 slots), because all it can
   do is move transfers into the time the link would idle. An oracle with the default budget of 8 recovers 13–16 ms
   per pass. The MLP recovers about the same but adds ~48 unused loads per pass (34 ms), so it is a net loss of
   3–4% at 512–992 slots, on 0/10 prompts faster. At 2,976 slots even the oracle is 5% slower than demand: the
   host is the limit there and planning adds host work.
   The model predicted that a smaller budget flips the sign, and it does (`step17_budget`, 768 slots, latency
   against demand in the same run): MLP budget 2 0.989 (10/10 prompts faster), budget 4 0.990 (9/10), budget 8
   1.036 (0/10); oracle budget 2 0.997, 4 0.982, 8 0.970. The default budget of 8 is what made the heads look
   harmful. The same run reproduced the earlier demand latency to 0.1% on every prompt.
   The measured ceiling is lower than the 38 ms bound: an oracle with budget 12 (almost every needed expert,
   95 unused loads per request) reaches 0.967, the same as budget 8; budget 16 over-fetches and is slower (1.016).
   So at 768 slots a perfect current-pass predictor is worth about 3%, the best MLP setting (budget 2) about 1%.
   (Superseded for 768 slots by the section "Prefetch with the simple head, second round" below: with a rate limit
   instead of a per-layer budget the same MLP reaches 5.8% and an exact oracle 7.9%.)
2. **The lever for a predictor is eviction, and it needs the next pass, not the current one.** Per pass 784 expert
   uses split into 401 used in the previous pass, 98 two passes ago, 97 three–four, 85 five–nine, 50 older and
   53 first-time (`step7_offline/miss_anatomy_validation.log`). LRU at 768 slots re-loads 214 of the 401; ENU 98;
   a rule that knows the future 0. The loads that no rule can avoid at 768 slots are 254 per pass.
3. **A next-pass ridge head on the same draft features works**: 3–4% lower latency than ENU alone at 512, 768 and
   992 slots, faster on 10/10 prompts each (`step15_next_runtime`). Its accuracy is modest (recall@16 0.594 against
   0.512 for use rate alone); an MLP is not better than ridge for it either.
4. **MLP vs ridge does not matter for latency** in any configuration measured.

## Prefetch with the simple head, second round (`step20_linkidle`, `step24_prefetch`, `step25_combiner`)

Prototype worktree `~/cs2430-bottleneck6` (= worktree 5 plus the scheduler changes below; patch in
`step24_prefetch/tree6_cumulative.patch`). All numbers: 96 tokens, cold cache, expected-next-use eviction and host
fixes on, ratio of latency to demand loading on the same prompts in the same run.

**Where the link is idle (768 slots).** Every load got a CUDA timing event, so the link's idle time is measured on
the GPU clock (`step20_linkidle/analyze_linklog.py`). Per verification pass in demand mode the link is busy 342 ms
and idle 38 ms: 31 ms between layers (0.65 ms per layer: the layer's kernel, the next layer's attention and the host
work up to the first load) and 6 ms between passes. That idle time is all prefetch can ever recover at this size
(10%). One copy takes 0.707 ms, so about one prefetch fits into each gap between layers.

**What was wrong with budget-based prefetch.**
1. Planning cost about 8 ms of host time per pass: every planning call rebuilt the protected set from all selected
   experts and walked ~2,860 candidates per pass, of which 99% were already resident. `VPR_PLAN_FAST=1` makes the
   same decisions (checked: identical admissions and counters in 12 configurations, `tree6_checks`) for 3 ms.
2. A per-layer budget of the top-ranked experts is spent on experts that are already resident. At 2,976 slots even
   the oracle with budget 8 prefetches only 15% of the loads a pass needs.
3. At 768 slots more than one prefetch per layer gap only reorders loads: the link has no idle time for it, and
   every wrong one costs a full copy (0.707 ms).
4. A prefetch issued right after a layer often took the slot of an expert that this layer's kernel was still
   reading, so its copy had to wait for the kernel and only half of the gap was used.

**The changes** (all opt-in, set per mode by the runner in `step24_prefetch`):
* score threshold in place of the fixed budget (`prefetch_min_score`; the MLP's scores are logits, so 0.85 means
  probability >= 0.7), so that the candidates are the likely experts that are *not* resident;
* rate limit (`prefetch_rate`): at most N prefetch loads per layer step, most probable first, issued after the
  running layer's own loads;
* with a rate limit, a prefetch never evicts an expert the layer that just ran has used;
* both heads in one pass (`dual` mode): MLP scores drive prefetch, next-pass ridge scores drive eviction;
* saturation gate (`prefetch_min_pass_loads`): prefetch only in a pass that follows a pass with at least N loads.

**768 slots, six benchmark prompts** (`rate_slots768` before the victim rule, `rate2_slots768` after):

| prefetch mode | latency vs demand | prompts faster | prefetch loads / unused per request |
|---|---|---|---|
| MLP, budget 8 (default; earlier run, 10 prompts) | 1.035 | 0/10 | 8,603 / 2,223 |
| MLP, budget 2 | 0.984 | 6/6 | 1,669 / 137 |
| MLP, probability >= 0.9, no rate limit | 0.984 | 6/6 | 3,788 / 294 |
| MLP, probability >= 0.7, 1 per layer step, before the victim rule | 0.964 | 6/6 | 2,293 / 309 |
| **MLP, probability >= 0.7, 1 per layer step** | **0.942** | 6/6 | 2,294 / 309 |
| MLP, probability >= 0.5, 1 per layer step, burst of 8 at pass start | 0.941 | 6/6 | 2,726 / 394 |
| MLP, probability >= 0.7, 2 per layer step, burst of 8 | 0.960 | 6/6 | 4,508 / 764 |
| oracle, budget 8 | 0.965 | 6/6 | 8,066 / 0 |
| exact oracle (every needed expert, nothing else), 1 per layer step | 0.928 | 6/6 | 2,387 / 0 |
| exact oracle, unlimited (ceiling) | 0.921 | 6/6 | 21,006 / 0 |

The link timeline of the rate-limited modes (`link_rate_slots768`) shows the mechanism: idle time between layers
falls from 32 ms to 3 ms per pass, total idle time from 38 ms to 12 ms. A burst at the start of a pass and a second
prefetch per step do not help. Combining the MLP's score with the scheduler's use rate (`step25_combiner`) raises
offline precision on not-recently-used experts by 2-7 points at equal threshold but changes nothing in latency
(0.964 with and without, before the victim rule).

**Both heads together, 768 slots, eight benchmark prompts** (`dual_slots768`, eviction rule `enu_next`):

| mode | latency | vs demand | prompts faster |
|---|---|---|---|
| demand (expected-next-use eviction, host fixes) | 19.21 s | – | – |
| next-pass ridge head for eviction only | 18.42 s | 0.959 | 8/8 |
| MLP head, rate-limited prefetch only | 18.08 s | 0.941 | 8/8 |
| both | 17.45 s | 0.909 | 8/8 |

The two gains are nearly independent (0.959 x 0.941 = 0.902).

**Held-out prompts** (12 from the test split, 768 slots, `heldout_dual_slots768`, `gate_heldout_slots768`):

| mode | vs demand | prompts faster |
|---|---|---|
| MLP, budget 8 (default) | 1.007 | 6/12 |
| MLP, budget 2 | 0.987 | 11/12 |
| MLP, probability >= 0.7, 1 per layer step | 0.943 | 11/12 |
| same, gated at 200 loads per pass | 0.940 | 11/12 (the twelfth: 1.002) |
| next-pass ridge head, eviction only | 0.955 | 11/12 |
| both heads | 0.906 | 11/12 |
| both heads, prefetch gated | 0.904 | 11/12 |
| exact oracle, unlimited | 0.918 | 12/12 |

The exception in every head mode is one short request with few loads (7,600 against 20,000-29,000 for the others):
its link is not saturated, so wrong prefetches are pure cost (1.027 ungated). The gate removes that (1.002; 37 of
its 40 decode passes are gated) and leaves the other prompts unchanged. The same request is also 4% slower with the
next-pass eviction head, which the gate does not touch. At 2,976 slots the gated setting costs 0.7% (1.007 against
1.017 ungated, `gate_slots2976`): what remains is the head's inference and the guided-pass bookkeeping.

**Large caches: prefetch has no headroom** (`fast_slots2976`, `fast_slots3968`, ten prompts each):

| mode | 2,976 slots | 3,968 slots |
|---|---|---|
| oracle, budget 8 (with cheap planning; 1.047 at 2,976 before) | 1.010 | 1.030 |
| MLP, budget 8 (1.060 at 2,976 before) | 1.022 | – |
| exact oracle, unlimited | 0.984 | 1.022 |
| MLP, probability >= 0.5 | 1.043 | 1.030 |
| MLP, probability >= 0.3 | 1.125 | 1.054 |
| MLP, probability >= 0.15 | 1.349 | – |

At 2,976 slots the exact oracle prefetches 3,083 loads per request; the 3,248 it leaves as demand loads are almost
all prefill, for which there is no prediction (prefill alone loads about 3,000 experts). A decode pass still gets
only 2.6 ms shorter (of 101 ms). The transfers were already hidden behind host work: a decode pass there is
limited by per-layer Python and GPU work, not by the link. Each unused prefetch costs about 0.4 ms. The MLP's
precision on experts that are not resident is low: 56% for its top 8, 48% at probability >= 0.5, 34% at >= 0.3.
Offline (`step25_combiner/train_prefetch_combiner.log`, validation split): for experts not used in the previous
pass, a pass needs 383; at probability >= 0.9 the MLP picks 93 with precision 0.93 (recall 0.23), at >= 0.5 it
picks 290 with precision 0.69 (recall 0.52).

## Loads for rejected draft tokens and speculation depth (`step23_positions`, `step21_gamma`)

A verification pass routes three positions: the last accepted token and the two draft tokens. From the recorded
routing of the ten benchmark prompts (508 passes; `step23_positions/position_waste.log`, held-out prompts agree):

* 40.8% of draft tokens are accepted; 50% of passes accept none, 18% one, 32% both. So 39% of all positions are
  computed for a token that is thrown away.
* A pass uses 788 distinct experts; 229 of them (29%) are used only by rejected positions.
* Simulated at 768 slots with the expected-next-use rule: 143 of 422 loads per pass (34%) are for experts that only
  rejected positions use, and 87% of those are evicted without ever serving a kept token. Per output token that is
  232 loads as run, 159 if rejected positions were not computed, 173 without speculation (one token per pass).
  At 2,976 slots: 52, 44 and 44.
* Whether an expert was used by a kept or only by a rejected position does not change its chance of being needed in
  the next pass (0.50 against 0.50; 0.07 if unused), so this gives the eviction head no new feature. Acceptance is
  only weakly predicted by the previous pass's outcome (0.60 after an accepting pass, 0.40 after a rejecting one).

Measured (demand mode, all fixes, ten prompts, 96 tokens; the fork's two-token check was relaxed at runtime inside
the runner process only, `VPR_RELAX_SPECULATION_CHECK=1`, no file of the vLLM fork was modified):

| 768 slots | latency | vs depth 2 | prompts faster | passes | loads | draft tokens accepted | same tokens as depth 2 |
|---|---|---|---|---|---|---|---|
| depth 3 | 21.96 s | 1.108 | 0/10 | 49.1 | 28,284 | 32% | 10/10 |
| depth 2 (the system's setting) | 19.78 s | – | – | 53.8 | 25,194 | 40% | – |
| depth 1 | 17.80 s | 0.903 | 10/10 | 63.5 | 22,231 | 52% | 10/10 |
| no speculation | 16.86 s | 0.861 | 8/10 | 96.0 | 19,084 | – | 3/10 |

| 2,976 slots | latency | vs depth 2 | prompts faster | passes | loads | same tokens as depth 2 |
|---|---|---|---|---|---|---|
| depth 3 | 7.61 s | 1.005 | 4/10 | 49.1 | 6,743 | 10/10 |
| depth 2 | 7.57 s | – | – | 53.8 | 6,353 | – |
| depth 1 | 8.04 s | 1.066 | 2/10 | 63.5 | 5,997 | 10/10 |
| no speculation | 9.53 s | 1.269 | 0/10 | 96.0 | 5,470 | 3/10 |

At 2,976 slots the order reverses: a pass costs about 100 ms whatever it loads, so fewer passes win and depth 2-3
is right. The best depth therefore depends on the cache size, and the crossover lies between 768 and 2,976 slots.

At a small cache the latency is set by loads, and speculation buys fewer passes with more loads: every step down in
depth is faster. The measured load reduction without speculation (24%) equals the simulator's (25%).
The no-speculation run is not like-for-like: its output differs from the speculative runs on 7 of 10 prompts (first
differing token between position 1 and 92), so those requests route different text; on the three prompts with
identical output it is 0.743, 0.898 and 0.862 of depth-2 latency. The run is deterministic within itself. That
speculative decoding at depths 1-3 agrees with itself but not with plain greedy decoding in this fork was not
investigated. The heads exist for depth 2 only, so none of these runs uses a head.

## What limits a pass at large caches (`step20_linkidle`, `step22_hostload`)

At 2,976 and 3,968 slots the link is idle 56-63 ms per pass (`link_slots2976`, `link_slots3968`), but that time
cannot be recovered by prefetch (previous section). The GPU-side interval from one layer's kernel to the next is
1.2-1.3 ms for a layer without loads (0.60 ms at 768 slots, where the layer's host work hides behind its nine
loads), and each load adds only 0.55-0.61 ms because part of the copy overlaps host work. A decode pass therefore
has a floor of about 48 x 1.25 + 7 = 67 ms that no residency policy removes: one host-GPU round trip per layer
(the host needs each layer's routing before it can map experts to slots).

Function timers on one clean request at 3,968 slots (`anatomy_slots3968_clean_request.log`; the second profiled
request ran in the host-stall regime and is not used), per pass, averaged over prefill and decode:

| where | ms per pass | note |
|---|---|---|
| model step in total | 133.7 | |
| waiting for the GPU at the 48 routing syncs | 37.5 | includes waiting for transfers |
| host work in the MoE-layer code | 60.7 | |
| - load admission | 19.7 | 186 us per load: 22 us are the two copy calls, 78 us the CUDA stream switch and submission around them, 60 us the free-slot search while the pool is still filling, 16 us a stream check |
| - launching the fused MoE kernel | 15.1 | 314 us per layer, vLLM's own Python |
| - releasing the layer's experts | 8.5 | called twice per layer |
| - end-of-layer bookkeeping | 4.6 | use-rate update of the eviction rule |
| - index copy, reader acquisition, output copy | 7.9 | |
| rest of the model step (attention, norms, draft, in eager mode) | 35.4 | |
| sampling | 4.6 | |

Across those rows, polling transfer completions costs 9.8 ms per pass (250 calls) and the per-call stream check
4.9 ms (300 calls). These are the remaining host costs worth attacking at large caches; none was changed here.

## Host stalls from kernel memory compaction (`step19_slowregime`)

The first 3,968-slot run was no faster than 2,976 slots (7.56 s against 7.57 s) although it loaded 29% fewer
experts. The cause is not capacity. Requests fall into two regimes, and 12 of its 20 measured requests were in the
slow one: every pass takes about 60 ms longer (shortest pass 132 ms instead of 74 ms), for whole runs of consecutive
requests, with identical tokens and identical load counts.

* During slow requests the kernel thread `kcompactd0` runs at 100% of a core, the host takes ~160,000 interrupts
  per second instead of ~3,500, and system CPU time goes from 0 to 6% (`vmstat_*.log`,
  `monitor/cpu_threads_top.log`). GPU utilisation and power go down, not up: the single host thread that drives the
  engine is being slowed, so every host timer in the scheduler grows by 1.4–1.8x.
* The compaction thread is failing, not working: 370 million page migrations failed against 6 million that
  succeeded since boot (`/proc/vmstat`, `kcompactd_*.txt`). The runtime pins the expert weights in host memory
  (about 58 GB), pinned pages cannot be moved, and after model loading the host has about 2 GB free because the
  checkpoint also sits in the file cache. That the pinned pages are the ones failing is my reading of these
  counters, not something I traced.
* It is not GPU memory: the PyTorch allocator made no device allocations or retries during requests and 3.2–4.9 GB
  of GPU memory stayed free (`memlog_*.jsonl`); lowering `gpu_memory_utilization` to 0.88 changed nothing.
* Bursts follow model loading in most jobs since the thread log began (`regime_scan.log` lists every flagged
  request). The team's protocol of reference requests first, measured requests second, hides most of them.
* Two mitigations were tried, two runs each, and neither is established. With proactive compaction off
  (`vm.compaction_proactiveness=0`, restored to 20 afterwards) one run still stalled for its first four requests.
  Dropping the file cache once the model is on the GPU stopped further wake-ups of the thread (0 in both runs),
  but in one run compaction work started during loading carried on through the first five requests.
* In all six reruns the measured block was clean and agreed to 1%: **6.6–6.7 s at 3,968 slots, 0.875–0.885 of
  2,976 slots per prompt**. The link share there is 48%; non-transfer time per pass is 26 ms above the small-capacity
  model.

Recommendation: record `kcompactd0` CPU time (or the `compact_*` counters) per request in the benchmark harness and
repeat any request during which it moved; and wait for the thread to go idle after model loading before measuring.

## Third round: stacked ladders and sweeps on ten common prompts (`step26_sweeps`, `step30_graphs`)

Every run here is new (24 Nov), on the same ten benchmark prompts, 96 tokens, cold cache, one repetition, in
worktree 6 with the runner of `step24_prefetch`. Graphs with every number below:
https://claude.ai/artifact/DnTA3Gd1B1AsLmdm3DPTg2 (private to its owner until shared). Hit rate is
1 - mandatory loads / expert uses; an expert that prefetch brought in before its use counts as a hit.
Ratios are means of the paired per-prompt ratio.

**Stacked changes** (each row adds one change to the row above; latency, ratio to the original at that size).

| Change | 64 slots | 768 slots | 2,976 slots |
|---|---|---|---|
| Original runtime (LRU, no prefetch) | 36.09 s | 30.07 s | 9.42 s |
| + expected-next-use eviction | (not run alone) | 22.65 s, 0.754 | 9.44 s, 1.001 |
| + host-path fixes | 32.28 s, 0.895 | 19.79 s, 0.659 | 7.61 s, 0.809 |
| + next-pass head for eviction | 32.45 s, 0.900 | 19.02 s, 0.633 | 7.92 s, 0.842 |
| + link-aware prefetch (MLP head) | 31.05 s, 0.861 | 18.00 s, 0.599 | 7.94 s, 0.844 |

Alone at 768 slots: eviction rule 0.754, host-path fixes 0.913, both 0.659. Alone at 2,976: 1.001, 0.808, 0.809.
Of the host-path fixes (against the eviction rule without them): group fast path 0.976 at 768 and 0.912 at 2,976;
asynchronous index copy 0.879 at 768 (not run alone at 2,976); both 0.875 and 0.808.

**Cache size** (latency in seconds; "heads" columns are ratios to the eviction rule + fixes at the same size).

| Slots | Original | Eviction rule + fixes | Hit rate | Next-pass head | Link-aware prefetch | Both heads | Default prefetch | Both heads vs original |
|---|---|---|---|---|---|---|---|---|
| 64 | 36.09 | 32.28 | 6.1% | 1.005 | 0.956 | 0.962 | 1.062 | 0.861 |
| 256 | 36.07 | 27.64 | 18.4% | 0.989 | 0.949 | 0.946 | 1.048 | 0.726 |
| 512 | 36.04 | 23.20 | 32.4% | 0.968 | 0.943 | 0.920 | 1.038 | 0.594 |
| 768 | 30.07 | 19.79 | 43.3% | 0.961 | 0.941 | 0.910 | 1.030 | 0.600 |
| 992 | 21.50 | 17.35 | 51.1% | 0.962 | 0.942 | 0.913 | 1.022 | 0.737 |
| 1,488 | 16.75 | 13.16 | 64.8% | 0.981 | 0.964 | 0.953 | 1.012 | 0.748 |
| 1,984 | 13.47 | 10.34 | 74.5% | 1.003 | 0.988 | 0.993 | 1.010 | 0.761 |
| 2,976 | 9.42 | 7.61 | 85.6% | 1.041 | 1.007 | 1.044 | 1.023 | 0.844 |
| 3,968 | 8.18 | 6.73 | 89.8% | 1.058 | 1.008 | 1.063 | 1.025 | 0.874 |

The heads pay while the link is the limit (up to about 1,500 slots) and cost time above 2,000 slots, where the
next-pass head still removes loads (6,353 -> 6,148 at 2,976) but adds 5 to 8.5 ms of host time per pass (see
`step28_headcost`). The original runtime with LRU has a 0% hit rate at 256 and 512 slots. The 1,488-slot row is from
`stack_slots1488_r2`, a rerun: in the first run (`stack_slots1488`, kept) two measured requests ran during a host
stall, and that run gave 13.60 s, 0.975, 0.936, 0.953, 1.006 and 0.770 for the same columns.

**Sweeps at 768 slots** (ratio to no prefetch in the same run).

| Prefetches per layer step | 1 | 2 | 3 | 4 | 8 | no limit |
|---|---|---|---|---|---|---|
| MLP head, probability at least 0.7 | 0.937 | 0.954 | 0.971 | 0.983 | 0.998 | 1.017 |
| Exact oracle | 0.931 | 0.923 | - | 0.921 | - | 0.923 |

| Threshold (probability), 1 per step | 0.1 | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| MLP head | 0.947 | 0.946 | 0.937 | 0.953 | 0.948 | 0.942 | 0.953 | 0.971 |

| Budget per layer, no rate limit | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| MLP head | 0.990 | 0.983 | 0.984 | 1.029 | 1.127 | 1.274 |
| Oracle ranking | 1.001 | 0.991 | 0.977 | 0.964 | 0.962 | 1.011 |

| Prefetch window (layers ahead) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Link-aware prefetch | 0.943 | 0.941 | 0.937 | 0.943 |
| Default prefetch (budget 8) | 1.020 | 1.024 | 1.029 | 1.040 |

| Eviction decay (no head; ratio to 0.9) | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | 1.0 |
|---|---|---|---|---|---|---|
| Latency ratio | 0.981 | 0.987 | 0.988 | 1 | 1.015 | 1.047 |
| Loads per request | 24,495 | 24,766 | 24,843 | 25,194 | 25,627 | 26,564 |

What they show: (1) one prefetch per layer step is the best pace, and the exact oracle is no better than 0.92 at
any pace even with a 92% hit rate, so the link is the ceiling and the simple head gets about nine tenths of it;
(2) the threshold is flat from 0.1 to 0.9 once prefetch is paced (run-to-run spread is about 0.006); (3) budget
without a rate limit raises the hit rate from 45% to 68% and the loads from 25,252 to 34,873, so a higher hit
rate is slower; (4) the window does not matter for paced prefetch (2,273 prefetches per request with a window of
1, of about 2,580 layer steps); (5) the eviction rule wants a short memory: 0.5 loads 2.8% fewer experts than the
0.9 used everywhere, and no decay is 4.7% slower.

**Speculation depth** (demand, eviction rule + fixes; ratio to depth 2 at the same size; 768 and 2,976 slots from
`step21_gamma`, 992 and 1,984 from `step26_sweeps`).

| Slots | None | 1 | 2 | 3 |
|---|---|---|---|---|
| 768 | 0.860 | 0.903 | 1 | 1.108 |
| 992 | 0.869 | 0.908 | 1 | 1.105 |
| 1,984 | 1.134 (n = 9) | 0.972 | 1 | 1.065 |
| 2,976 | 1.262 | 1.060 | 1 | 0.999 |

Below about 2,000 slots fewer draft tokens are faster, because each draft token adds loads (768 slots: 22,231 /
25,194 / 28,284 per request at depth 1 / 2 / 3) and the link is the limit. Without speculation the output differs
from the speculative runs on 7 of 10 prompts, so that column is not like-for-like. The `step21_gamma` runs predate
`VPR_PLAN_FAST`; it acts only when prefetch runs (demand at 768 slots: 19.78 s without it, 19.79 s with it).

`step30_graphs`: `collect.py` (every measured request of every step -> `all_requests.csv`), `build_data.py` (one
row per plotted point -> `figures.json`), `refresh.sh` (sync from the instance and rebuild), `render_check.py`
(local headless-Chrome check of the page in `page/`).

## Host cost of the next-pass head, and scoring it on the GPU (`step28_headcost`)

With the CPU-scored next-pass head, a pass has 5 to 8.5 ms more non-transfer time than demand loading in the same
run (+5.5 ms at 768 slots, +7.0 at 1,984, +8.5 at 2,976), although the head removes loads. The head is one
4,096 x 6,144 float32 product per pass (a 100 MB matrix): 2.6 ms in the run by its own counter, and the scheduler
bookkeeping of `enu_next` adds about 0.13 s per request; the rest is not attributed. `step28_headcost/
capacity_experiment.py` is a copy of the `step24_prefetch` runner with one opt-in flag, `--next-head-gpu`, that
evaluates the same product on the GPU (0.32 to 0.37 ms; largest score difference to the CPU version 4.8e-7,
asserted at start-up). Nothing else differs; the MLP head stays on the CPU. Ten prompts, 96 tokens, ratio to demand
in the same run:

| Slots | Next-pass head, CPU | Next-pass head, GPU | Both heads, CPU | Both heads, GPU | Head's extra ms per pass, CPU -> GPU | Loads (next-pass head), both |
|---|---|---|---|---|---|---|
| 768 | 0.961 | 0.949 | 0.910 | 0.898 | 5.5 -> 1.2 | 23,672 |
| 1,984 | 1.003 | 0.978 (10/10 faster) | 0.993 | 0.970 (10/10) | 7.0 -> 2.1 | 10,762 |
| 2,976 | 1.041 | 0.996 | 1.044 | 1.005 | 8.5 -> 2.2 | 6,148 |

Load counts are identical between the CPU and GPU versions in every mode. With the GPU-scored head the full stack
is at 0.591 of the original runtime at 768 slots, 0.746 at 1,984 and 0.802 at 2,976 (0.600, 0.761, 0.844 with
the CPU-scored head). At 2,976 slots the heads no longer cost time, and they do not gain any either.

## Ceilings with perfect knowledge, and current-pass scores in eviction (`step29_bothoracle`, 24 Nov, after the pivot)

Prototype worktree `~/cs2430-bottleneck7` = worktree 6 + one opt-in scheduler attribute, `evict_pass_scores`
(`step29_bothoracle/tree7_cumulative.patch`; with the attribute at None the code path is worktree 6's; 314 CPU unit
tests pass, `cpu_tests_tree7_flags_off.log`). The runner copy in `step29_bothoracle` adds mode `oraclexn` (exact oracle
for prefetch plus exact knowledge of the next recorded verification pass for eviction; `oraclexn:0` = eviction side
only) and the suffix `+g` (the eviction estimate reads the current-pass scores for layers not yet run). Ten prompts,
96 tokens, both heads scored on the GPU, ratio to demand in the same run (rows marked * are from `step28_headcost`):

| Configuration | 768 slots | copies | 1,984 slots | copies |
|---|---|---|---|---|
| No head | 1 | 25,194 | 1 | 11,257 |
| Link-aware prefetch, MLP head * | 0.940 | 25,491 | 0.987 | 11,377 |
| Perfect prefetch (1 per layer step), history-based eviction | 0.927 | 24,986 | 0.944 | 11,175 |
| Next-pass head for eviction * | 0.949 | 23,672 | 0.978 | 10,762 |
| Perfect next-pass eviction, no prefetch | 0.868 | 21,132 | 0.977 | 10,472 |
| Both heads | 0.898 | 24,145 | 0.967 | 10,871 |
| Perfect prefetch and perfect next-pass eviction | 0.745 | 19,616 | 0.903 | 10,178 |
| Both heads + `+g` | 0.899 | 24,181 | 0.964 | 10,801 |
| Both perfect + `+g` | 0.745 | 19,636 | 0.902 | 10,164 |

The heads reach 40% (768 slots) and 35% (1,984) of the gain perfect knowledge of both passes gives. At 768 slots the
shortfall is in eviction (the next-pass head reaches 39% of the perfect-eviction gain, the MLP head 82% of the
perfect-prefetch gain); at 1,984 it is in prefetch (24%; the head's prefetch is gated at 200 loads per pass and
issues 524 prefetches per request against the oracle's 2,350). `+g` changes nothing measurable, for the heads or the
oracle: experts selected for prefetch were already protected from eviction. Perfect eviction here knows one pass
ahead, not the whole future. In the combined oracle run the experts marked for the current pass are protected from
eviction, which the eviction-only run does not have, so the combined gain exceeds the product of the two.

MLP head scored on the GPU (`step28_headcost/mlpgpu_slots*`, flag `--mlp-head-gpu`): no measurable change (link-aware
prefetch 0.941 -> 0.940 at 768 slots, 0.988 -> 0.987 at 1,984, 1.007 -> 1.003 at 2,976; identical load counts;
scoring takes about 0.2 ms on either device).

`step30_graphs` holds the page source and data builder that include these results (`refresh.sh`, `build_data.py`,
`page/index.html`).

## Original runtime only: budget, midterm reproduction, loaded space with timelines (`step32`-`step35`, 25 Nov)

After the pivot was dropped, the object of study is the midterm system: LRU eviction with protection of the selected
experts, the original host path, top-8-per-layer prefetch over the next 4 layers, no pacing. All runs below use
worktree 6 with every flag off (`--eviction-rule lru`); paging only above 992 slots. Cache size is reported as
"loaded" = 100 x slots / 6,144.

**Prefetch budget** (`step32_original_tradeoff/budget_slots{512,768}`, ten prompts, 96 tokens; latency relative to no head):

| budget per layer | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| MLP head, 8.3% loaded | 0.968 | 0.939 | 0.904 | 0.880 | 0.913 | 0.988 |
| oracle, 8.3% loaded | 0.968 | 0.934 | 0.881 | 0.800 | 0.742 | 0.722 |
| MLP head, 12.5% loaded | 0.978 | 0.958 | 0.932 | 0.930 | 0.967 | 1.035 |
| oracle, 12.5% loaded | 0.980 | 0.951 | 0.900 | 0.814 | 0.749 | 0.715 |

The share of the MLP head's prefetches that are never used rises from 4% (budget 1) to 37% (budget 16).

**Midterm reproduction** (`step33_midterm_repro`, the midterm's own script and protocol: six policies, ten prompts,
24 tokens, three repetitions, 64 and 8 slots). `team_code` = the team's tree (all 39 recorded source hashes
unchanged), `prototype_flags_off` = worktree 6 with flags off. `compare.py` writes `comparison.json`. Both reruns make
exactly the midterm's number of copies and use the same share of prefetches; ratios to no head differ from the
midterm by at most 0.0004 (team code) and 0.0016 (worktree 6); mean latency by at most 0.9%.

**Timeline log, version 2** (`step34_loaded_space/capacity_experiment.py --timeline N`, analysed by
`step34_loaded_space/analyze_timeline.py OUT RUN_DIR...`). After the measured requests, N prompts per mode are run
again with hooks on `backend.load`, `scheduler.prepare_layer/ensure_experts/finish_layer` and
`tracker.demand/evict`, and one CUDA timing event per copy and per layer kernel. One `timeline/<mode>__<prompt>.npz`
per request. `--repeats 0` gives timeline-only runs. Definitions used by the analysis:

* copy types: on-demand; good prefetch (used before it is evicted; "late" if still in flight at first use); bad
  prefetch (evicted or request ended without a use);
* stall = from the host entering `ensure_experts` to the GPU completion of the last copy the layer needs;
* a copy is *exposed* while a layer is stalled and *hidden* otherwise; hidden time is split into the part that
  overlaps host management ("behind dispatch") and the rest ("behind computation"); compute time = base time;
* management = `prepare_layer` + `ensure_experts` after the stall ended + `finish_layer` after the layer's kernel
  completed (this is where prefetch dispatch runs) + ranking in `begin_pass`; predictor = the head's counters;
  base = latency - stall - management - predictor;
* a pass runs from the end of layer 47 of the previous pass to the end of its own layer 47 (pass 0 = prompt pass).

Checks: the analysis reproduces a hand-computed synthetic timeline; on real runs it asserts that copy, prefetch and
used-prefetch counts equal the runtime's counters. Smoke run (`smoke_slots8`, 8 slots, 24 tokens): GPU and host
clocks agree to 1e-5, copies complete in submission order, base time equal across modes (2.93-2.95 s), latency with
the log 0.4-0.7% above the same request without it.

**Runs** (job scripts in `step34_loaded_space/jobs`; ten prompts, 96 tokens, cold cache):
`loaded_slots<N>` = no head, MLP head, oracle at 13 sizes from 8 to 3,968 slots, measured once and once more with the
timeline; `budget_slots{512,768}` = budgets 1-16 for MLP head and oracle, timeline only; `planfast_slots{768,1984,2976}`
= the same three configurations with `--plan-fast` (cheaper prefetch planning, same decisions), timeline only.
`ridge_slots<N>` (25-26 Nov) = no head and the current ridge head (`new_ridge`, weights sha256 `bfd1ce75...`, the file
named in the midterm benchmark's manifest) at the same 13 sizes, measured once and once more with the timeline.
`sync_step34.sh` pulls finished runs and reruns the analysis and `build.py`.

Latency ratio to no head (mean of per-prompt ratios, measured requests):

| loaded | 0.13% | 0.52% | 1.0% | 2.1% | 4.2% | 8.3% | 10.4% | 12.5% | 16.1% | 24.2% | 32.3% | 48.4% | 64.6% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slots | 8 | 32 | 64 | 128 | 256 | 512 | 640 | 768 | 992 | 1,488 | 1,984 | 2,976 | 3,968 |
| no head, s | 48.75 | 37.60 | 36.27 | 36.06 | 36.06 | 36.12 | 35.56 | 30.07 | 21.35 | 16.82 | 13.45 | 9.53 | 8.19 |
| MLP head | 1.115 | 1.457 | 1.009 | 0.990 | 0.956 | 0.879 | 0.852 | 0.928 | 0.968 | 0.983 | 1.000 | 1.039 | 1.053 |
| oracle | 1.024 | 1.328 | 0.941 | 0.920 | 0.882 | 0.799 | 0.766 | 0.813 | 0.920 | 0.936 | 0.959 | 1.018 | 1.052 |

What the timelines show (MLP head unless stated; seconds per request):

* Stalls are 77-78% of a request up to 12.5% loaded (no head 86-88%), 61% at 32.3%, 37% at 64.6%. The predictor is
  24 ms per request. Prefetch dispatch and cache management is 3.6 s at 1.0% loaded, 1.7 s at 12.5%, 1.0 s at 32.3%,
  1.2 s at 64.6% (6-14% of the request); it fits 0.40 s + 0.16 ms per prefetch issued.
* Change against no head, split exactly (latency = link time of all copies - hidden copy time + time outside
  stalls). At 10.4% loaded: needed copies -5.39, bad prefetch copies +1.51, hidden behind computation -2.07, hidden
  behind dispatch -1.56, dispatch +1.93, other +0.26, net -5.31. The needed-copies term (experts selected by the head
  are protected from eviction) exists only from 1% to 16% loaded; hidden-behind-computation is about 2 s at every
  size up to 12.5% and 0.15 s at 64.6%; dispatch exceeds the copies that run during it by 0.3-0.45 s at every size.
  From 48.4% loaded dispatch and other host costs exceed the gain, for the oracle too (1.018, 1.052).
* Of prefetch copy time at 12.5% loaded, 47% is exposed (a layer waits), 21% runs during dispatch and 32% is hidden
  behind computation (17% at 1.0% loaded, 71% at 64.6%). Hidden copies cover 43-46% of compute time up to 12.5%
  loaded. Mechanism: prefetches are dispatched after each layer and queue ahead of the next layer's demand copies;
  a layer with a miss waits for the whole queue. Copies hide during dispatch (0.6-1.3 ms per layer step) and in the
  0.8 ms between dispatch and the next layer (83-90% covered); the other ~1 ms of compute per layer step comes
  after a stall, when the queue is empty.
* The link is busy 87-88% of the request without a head and 90-92% with the MLP head from 1% to 10% loaded
  (7.0 GiB and 0.65 s per verification pass without a head, of which 0.08 s is computation).
* Below 1% loaded prefetching thrashes: 62% of prefetches are never used at 0.52% (oracle 50%), 51% at 0.13%.
* Budget at 12.5% loaded: bad share 4.7% (budget 1) to 37.5% (16); from 8 to 16 the head issues 12,517 more
  prefetches of which 6,072 are bad; stall behind bad copies 0.73 s -> 4.11 s, dispatch 1.74 s -> 4.14 s, link
  5.46 -> 6.19 GiB per pass (no head 5.69).
  At 8.3% loaded: bad share 4.2% to 36.5%; from 8 to 16, 15,175 more prefetches of which 7,564 are bad; stall behind
  bad copies 1.15 s -> 5.52 s, dispatch 2.40 s -> 5.66 s, link 6.32 -> 7.23 GiB per pass (no head 7.00).
* `--plan-fast` (not part of the original runtime) lowers dispatch by 0.3 s per request with identical copy counts:
  ratio 0.929 -> 0.921 at 12.5% loaded, 1.002 -> 0.979 at 32.3%, 1.038 -> 1.003 at 48.4%.
* Ridge head against MLP head (separate runs, each ratio against its own no head; no-head means of the two runs differ
  by up to 1.2%). Ratio to no head, MLP / ridge:

  | loaded | 0.13% | 0.52% | 1.0% | 2.1% | 4.2% | 8.3% | 10.4% | 12.5% | 16.1% | 24.2% | 32.3% | 48.4% | 64.6% |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | MLP | 1.115 | 1.457 | 1.009 | 0.990 | 0.956 | 0.879 | 0.852 | 0.928 | 0.968 | 0.983 | 1.000 | 1.039 | 1.053 |
  | ridge | 1.117 | 1.457 | 1.014 | 0.994 | 0.957 | 0.883 | 0.854 | 0.932 | 0.972 | 0.991 | 1.009 | 1.053 | 1.073 |

  Hit rate within 0.1 points at every size; ridge bad share equal or up to 1.6 points lower; same number of prefetches
  up to 2.1% loaded, 216 against 268 per request at 64.6%. The ridge head scores in 137 ms per request against 24 ms
  (coef 6,144 x 4,096 = 25.2 M weights against 2.6 M; both on the CPU). The ratio gap times the no-head latency is
  0.00-0.18 s, mean 0.11 s = the extra scoring time; as a ratio it is <= 0.005 up to 16.1% loaded (within the 0.003
  run-to-run variation) and 0.008 / 0.009 / 0.014 / 0.021 at 24.2% / 32.3% / 48.4% / 64.6%.
* The host-stall filter is not applied below 24 slots (a layer runs in several rounds there). Latency with the
  timeline log is -0.2% to +1.4% of the same request without it.

**Page** (`step35_loaded_page`): `build.py ROOT` -> `figures.json`; `parts/make_timeline_body.py` -> section
templates; `parts/texts.json` = headings and paragraphs written from the numbers; `parts/assemble.py --timeline` ->
`page/index.html`; `render_check.py OUT` renders it locally. Published as
https://claude.ai/artifact/QU8xgJ42oNavxELhHFVwm6.

## Other measured dimensions

* Warm cache (kept across requests): at 2,976 slots time to first token 2.25 s -> 1.35 s; nothing at 992 (`step9_warm`).
  With all fixes at 2,976 slots (`step12_combined/allwarm_slots2976`): 7.6 s cold -> 6.3 s warm (0.834 per prompt,
  10/10), time to first token 2.24 s -> 1.01 s, loads per request 6,353 -> 4,551. The MLP is still a loss when warm
  (1.067, 0/10).
* Held-out prompts (12 from the test split, `step13_heldout`, 768 slots) repeat the picture: original 27.3 s,
  ENU + host fixes 17.7 s (0.647 per prompt, 12/12), next-pass head 16.8 s (0.954 against demand in the same run,
  11/12), oracle prefetch 0.973, MLP prefetch with budget 8 1.014 (5/12).
  At 2,976 slots on the same prompts: original 8.5 s, ENU + host fixes 6.9 s (0.819, 11/12). Prefetch is a loss
  there on both code paths, even with the oracle (original path: MLP 1.034, oracle 1.032, 0/12 faster each;
  with fixes: MLP 1.044, oracle 1.068, 1/12 each).
  At 64 slots on the original path (the team's configuration): demand 34.7 s, MLP prefetch 0.986 (11/12), oracle
  0.942 (12/12). So the team's setting is the one place where the MLP helps on the original path, by 1.4%.
* Time to first token is ~2.2 s at every capacity when cold: prefill needs ~3,000 experts, all compulsory loads.
* Copy calls are truly non-blocking (7–18 microseconds each at any burst depth) and transfers do not slow a
  concurrent compute loop (`step18_enqueue`). The runtime's host cost per load is ~0.17 ms against 0.025 ms for the
  two bare copy calls; it hides behind the link at small capacity and shows at large capacity.
* Global expert popularity is a dead end (simulation, `step7_offline/prior_validation.log`): the 768 most popular
  experts cover only 31% of uses (2,976: 80%), and using popularity as the eviction rule's prior changes loads by
  under 2% at any capacity; weighting it more makes things worse. What matters is the current request's recent use.
* Known defect, fixed in `~/cs2430-bottleneck5` (`step12_combined/backpressure_prototype.patch`): with the fast path
  and the asynchronous index copy the host can run ahead of the GPU and exhaust the reader-record bound
  (2 x slots), which killed the 64-slot run (`step12_combined/all_slots64/failure.json`). Runs at 512 slots and
  above never reached the bound. The fix waits for the compute stream and retries. The rerun on the fixed worktree
  completed with reference-identical tokens (`step12_combined/all_slots64_fixed`, 5 prompts): demand 31.8 s, which
  is 0.886 of the original path at 64 slots; oracle prefetch 0.994, MLP prefetch (budget 8) 1.056.
* Speculation depth: first attempt (`step16_gamma`) stopped at the fork's two-token check; measured later with a
  runtime-only relaxation, see "Loads for rejected draft tokens and speculation depth".
* Link utilisation from `nvidia-smi dmon` (`monitor/`): 92–93% at 64 and 768 slots, 55–60% at 2,976.

## Folder index

| folder | content |
|---|---|
| `step1_existing` | re-analysis of the team's existing runs |
| `step2_microbench` | raw link rate, host bookkeeping microbenchmark |
| `step3_prototype` | capacity-independent bookkeeping (patch, decision-fingerprint check) |
| `step4_capacity` | 64 / 768 / 992 slots, original vs prototype |
| `step5_paged` | paged pool: 2 x 992 and 3 x 992 slots |
| `step6_midband` | 768 slots, three heads + oracle; exported head rankings |
| `step7_offline` | laptop simulators: eviction rules, foresight horizons, miss classification, predicted pass time |
| `step8_anatomy` | per-function timers and cProfile at 64 / 992 / 2,976 slots |
| `step9_warm` | cache kept across requests |
| `step10_eviction` | ENU eviction rule (`VPR_EVICTION_RULE=enu`), 768 and 992 slots |
| `step11_fastpath` | group fast path (`VPR_GROUP_FASTPATH=1`), async index copy (`VPR_ASYNC_REMAP=1`) |
| `step12_combined` | all fixes at 64 / 1,984 / 2,976 / 3,968 slots; warm cache at 2,976 |
| `step13_heldout` | same comparisons on 12 held-out test-split prompts |
| `step14_next_pass` | training of the next-pass head (ridge, combiner, MLP check) |
| `step15_next_runtime` | next-pass head used for eviction (`VPR_EVICTION_RULE=enu_next`), 512 / 768 / 992 slots |
| `step16_gamma` | speculation depth 1 and 3: runner only, blocked by the fork's two-token check |
| `step17_budget` | prefetch budget 2 / 4 / 8 at 768 slots |
| `step18_enqueue` | no-model check that copy submission is non-blocking |
| `step19_slowregime` | 3,968 slots six times with host and GPU side logs; compaction-off and cache-drop tests; `regime_scan.py` |
| `step20_linkidle` | GPU-side timeline of every load and layer (`--linklog`), 768 / 2,976 / 3,968 slots; `analyze_linklog.py` |
| `step21_gamma` | speculation depth 1, 3 and none against depth 2, 768 and 2,976 slots; `compare_gamma.py` |
| `step22_hostload` | function timers and cProfile at 3,968 slots with all fixes |
| `step23_positions` | loads attributable to rejected draft positions, from recorded routing (CPU) |
| `step24_prefetch` | planning prototype (worktree 6): cheap planning, score threshold, rate limit, both heads, gate; checks |
| `step25_combiner` | offline precision of the MLP head on not-recently-used experts; score + use-rate combiner |
| `step26_sweeps` | ten-prompt runs for the graphs: stack and original runtime at nine cache sizes, isolation runs, rate / threshold / budget / window / decay sweeps at 768 slots, depth at 992 and 1,984 |
| `step28_headcost` | next-pass head scored on the GPU (`--next-head-gpu` in a runner copy) at 768 / 1,984 / 2,976 slots |
| `step29_bothoracle` | both-decisions oracle and current-pass scores in eviction (worktree 7), 768 and 1,984 slots |
| `step30_graphs` | request table, figure table and page source of the graphs (after the pivot); refresh and render-check scripts |
| `step31_original_mlp` | page and data builder for "Original runtime: MLP head vs no head" (https://claude.ai/artifact/QU8xgJ42oNavxELhHFVwm6): only `step26_sweeps/orig_slots*`, modes demand and new_mlp |
| `step32_original_tradeoff` | original runtime: prefetch budget 1-16 for MLP head and oracle at 512 and 768 slots |
| `step33_midterm_repro` | midterm benchmark rerun on the team's code and on worktree 6 with flags off; `compare.py` |
| `step34_loaded_space` | original runtime at 13 loaded sizes with per-copy timelines (`--timeline`), budget sweep with timelines; `analyze_timeline.py` |
| `step35_loaded_page` | page and data builder for the baseline artifact in "loaded %" terms |
| `queue`, `monitor` | job scripts and logs in run order; 1 Hz GPU and CPU-thread monitors |

Scripts at the top level: `summarize_runs.py` (per-run table with paired per-prompt ratios), `time_budget.py`
(scheduler counters per run), `latency_model.py` (the fit above).

## Caveats

* Pool sizes are different memory budgets; compare policies only within one row. The 2,976-slot runs use
  `gpu_memory_utilization=0.9` (42.6 GB allocated), the 3,968-slot runs 0.92 or 0.88, the others 0.5.
* Ten prompts, one repetition, cold cache before every request (the team's protocol). Differences quoted as
  "n/10 prompts" are paired on the same prompts in the same process.
* The eviction rule, the paged pool and the next-pass head change methodology, not just speed; they are
  prototypes for the team to accept or reject, and none is in the main tree.
* The next-pass head and its combiner were fitted on the 1,463 training requests of the merged dataset
  (`experiments/vpr_merged_20261106_v1`: 1,613 requests, 114,172 passes; train 1,463 / validation 75 / test 75;
  sources Alpaca, GSM8K, ARC, MBPP and 100 team-written prompts), ridge strength chosen on validation. The ten
  benchmark prompts do not occur among its 1,613 prompts (checked by text on 24 Nov: no exact or contained match,
  largest word overlap 0.22). An earlier version of this note named only the 500-prompt workload, which is where the
  validation and test requests come from. Simulator numbers are decode passes only (the dataset has no prefill routing).
* Second-round runs (`step20`-`step25`) use 3-12 prompts as stated with each table, one repetition; none of their
  measured requests ran in the host-stall regime (`regime_scan.py`), but one of the two profiled requests in
  `step22_hostload` did and is excluded. Rate limit, threshold, gate and the two-head mode are scheduler changes
  for the team to accept or reject; cheap planning alone does not change any decision.
* Worktree 6 checks (`step24_prefetch/tree6_final_checks`, on the final code): decision fingerprints with all flags
  off equal to the earlier worktrees; fast planning identical to the original planning in 12 configurations
  (admissions and counters); 314 CPU unit tests pass with flags off; 11/11 transfer-correctness cases pass. Every
  measured request reproduced its reference token IDs (the runner asserts it).
* 28 of 2,070 measured requests (all from the first round) ran in the host-stall regime described above: 12 in `step12_combined/all_slots3968`
  (superseded by the six reruns in `step19_slowregime`), 10 in `step6_midband/slots768`, 5 in
  `step10_eviction/enu_slots992`, 1 in `step10_eviction/enu_slots768`. Setting those to the run's normal per-pass
  cost moves the affected means by 1–5% (992 slots with ENU: 20.6 s -> 20.1 s; 768 slots original: 30.4 -> 30.1 s)
  and changes no conclusion. I had first put these down to CPU jobs of mine. The thread log shows compaction
  bursts during both `step10_eviction` runs; `step6_midband` predates the log, so its cause is not known.
