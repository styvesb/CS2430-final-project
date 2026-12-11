# Transfer/compute overlap check (Dec 11)

Raw data (gitignored): `experiments/transfer_overlap_v1/` (microbench.json, slots768/, slots256/, analysis*/).
10 prompts x 24 tokens, one timeline-profiled request per prompt and mode, profiler overhead ~0.3%.

## Microbenchmark (torch only, `benchmarks/overlap_microbench.py`)
- Expert copy 0.706 ms (13.4 GB/s). Compute alone 37.3 ms; with 16 concurrent copies 37.6 ms -> overlap efficiency 97.5% (memory-bound kernels 97.0%). Compute slows ~1%.
- Head-of-line: a demand copy queued behind 16 prefetches finishes in ~11.8 ms (ideal 0.71) on the same stream, a second stream and a high-priority stream alike. The copy engine serializes; stream priority cannot fix it.

## Live timelines (per-request means, ms)
| slots | mode | latency | stall | loads | good-prefetch copy hidden | host management |
|---|---|---|---|---|---|---|
| 768 | demand@lru | 9,660 | 8,490 | 11,878 | - | 20 |
| 768 | demand@enu | 7,740 | 6,540 | 9,051 | - | 46 |
| 768 | ours (residual+cal+ENU+la1) | 7,630 | 6,180 | 9,062 | 80.8% | 278 |
| 768 | oracle exact + Belady | 5,170 | 2,530 | 6,569 | 89.6% | 1,340 |
| 256 | demand@lru | 10,921 | 9,696 | 13,589 | - | 20 |
| 256 | demand@enu | 9,664 | 8,427 | 11,728 | - | 45 |
| 256 | ours | 9,454 | 7,840 | 11,737 | 75.9% | 401 |
| 256 | oracle exact + Belady | 8,175 | 4,333 | 11,016 | high | 2,402 |

## Reading
- Overlap is implemented correctly and works: most prefetch copy time is hidden.
- Most of the speedup comes from fewer loads (ENU), not from hiding. The link is ~90-95% busy, so hiding is capped near per-pass compute (~10%).
- Prefetch gains are largely paid back by host planning/dispatch (management) time: ours hides ~0.36 s (768) / ~0.57 s (256) but spends ~0.23 s / ~0.36 s more on management than ENU alone.
- Exact-oracle prefetch at 256 slots is link-bound (11,016 loads x 0.706 ms = 7.8 s of 8.2 s).
