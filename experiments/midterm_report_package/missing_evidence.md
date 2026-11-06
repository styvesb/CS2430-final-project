Missing or deliberately unavailable evidence

- Exact GPU stall duration and H2D/compute overlap: CUDA event instrumentation and profilers disabled for unbiased primary latency.
- Ready-versus-in-flight cache-hit split: optional async event/scan metrics disabled.
- True per-token kernel TPOT: speculative bursts expose frontend delivery events, not individual device-token completion times.
- Test-set predictor learning curve and multi-seed uncertainty: only two validation-selected final heads were tested once.
- Serving concurrency, warm-cache matrix, long generations and native full-residency comparison: outside this round.
- Dollar cost: AWS region/purchase option not established.
