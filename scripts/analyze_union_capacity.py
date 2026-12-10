"""Summarize verified paired results and GPU memory across global capacities."""
import csv
import json
from pathlib import Path
import statistics
import sys

from analyze_live_predictors import checked, paired, read, summarize
from run_union_capacity import memory_peak

POLICIES = ("demand", "union_residual")
METRIC = "amortized_decode_ms_per_token_after_first"


def timing_pair(groups, metric):
    if metric == METRIC:
        return paired(*groups)
    # Reuse the same prompt-cluster bootstrap for request latency and TTFT.
    return paired(*[[dict(r, timing={METRIC: r["timing"][metric]}) for r in g] for g in groups])


def inspect_capacity(root, folder, manifest):
    slots = int(folder.name[5:])
    memory = json.loads((folder / "memory_end.json").read_text())
    assert memory["kv_blocks"] == manifest["expected_kv_blocks"]
    diagnostics = read(folder / "requests.jsonl")
    diagnostics = [r for r in diagnostics if r["kind"] == "correctness"]
    refs = {r["prompt_id"]: r for r in diagnostics if r["policy"] == "demand"}
    assert len(refs) == 10 and len(diagnostics) == 20
    for r in diagnostics:
        checked(r, refs[r["prompt_id"]])
    rows = read(folder / "measured.jsonl")
    expected = {(p["id"], rep) for p in manifest["prompts"] for rep in range(3)}
    groups = {p: [r for r in rows if r["policy"] == p] for p in POLICIES}
    assert len(rows) == 60
    for g in groups.values():
        assert len(g) == 30 and {(r["prompt_id"], r["repeat"]) for r in g} == expected
        for r in g:
            assert r["slots"] == slots
            checked(r, refs[r["prompt_id"]])
    contrasts = {label: timing_pair((groups["union_residual"], groups["demand"]), field)
                 for label, field in (("decode", METRIC), ("request", "request_latency_ms"),
                                      ("ttft", "ttft_ms"))}
    peak, total = memory_peak(root, slots)
    records = {}
    for policy, g in groups.items():
        result = summarize(g, [r for r in diagnostics if r["policy"] == policy])
        counts = result["diagnostic_totals"]
        ready, pending = counts.get("ready_hits", 0), counts.get("in_flight_hits", 0)
        schedules = [r["diagnostics"]["execution"]["scheduler"] for r in g]
        records[policy] = dict(
            slots=slots, policy=policy, runs=len(g), emitted_tokens=result["emitted_tokens"],
            cache_allocated_bytes=g[0]["setup"]["bytes"], kv_blocks=memory["kv_blocks"],
            kv_allocated_bytes=memory["kv_bytes"], device_sampled_peak_mib=peak or None,
            device_total_mib=total or None, torch_peak_allocated_bytes=memory["peak_allocated_bytes"],
            torch_peak_reserved_bytes=memory["peak_reserved_bytes"],
            mean_decode_ms_per_token=result["mean_decode_ms_per_token"],
            decode_tokens_per_second=result["decode_tokens_per_second"],
            decode_ms_per_token_sd=result["stdev_decode_ms_per_token"],
            mean_request_ms=result["mean_request_ms"], mean_ttft_ms=result["mean_ttft_ms"],
            max_realized_occupancy=max(r["diagnostics"]["execution"]["peak_occupancy"] for r in g),
            mean_evictions=statistics.mean(r["diagnostics"]["execution"]["cache_evictions"] for r in g),
            mean_victim_candidates_examined=statistics.mean(s["victim_candidates_examined"] for s in schedules),
            mean_victim_selection_ms=statistics.mean(s["victim_selection_ns"] for s in schedules)/1e6,
            ready_at_acquire_count=ready, acquire_count=ready+pending,
            prefetch_ready_first_host_demand=counts.get("prefetch_ready_at_first_host_demand", 0),
            prefetch_used_with_readiness=counts.get("prefetch_host_readiness_used", 0),
            diagnostic_gpu_wait_ms_per_request=counts.get("gpu_wait_bracket_ns", 0)/1e7,
            live_predictor_gpu_us_per_call=(counts["predictor_gpu_union_residual_ns"]
                /counts["predictor_gpu_union_residual_calls"]/1000
                if counts.get("predictor_gpu_union_residual_calls") else None),
            **result["mean_request_counters"])
        for kind, stats in contrasts.items():
            value, (lo, hi) = stats["change_pct"], stats["ci95_pct"]
            records[policy].update({f"{kind}_change_pct": value, f"{kind}_ci_low_pct": lo,
                                    f"{kind}_ci_high_pct": hi} if policy == "union_residual" else
                                   {f"{kind}_{suffix}": None for suffix in
                                    ("change_pct", "ci_low_pct", "ci_high_pct")})
    return records, contrasts


def plot(root, results, anchors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for policy, label in zip(POLICIES, ("Demand-only / LRU", "Union residual MLP")):
        x = list(results)
        line, = ax.plot(x, [results[n][policy]["mean_decode_ms_per_token"] for n in x],
                        marker="o", label=label)
        if anchors:
            ax.plot(list(anchors),
                    [anchors[n][policy]["mean_decode_ms_per_token"] for n in anchors],
                    linestyle="none", marker="o", markerfacecolor="none",
                    color=line.get_color())
    ax.set(xscale="log", xlabel="Global expert-cache slots (log scale)",
           ylabel="Decode latency (ms per emitted token)")
    from matplotlib.ticker import NullLocator
    capacities = sorted(set(results) | set(anchors))
    ticks = [n for i, n in enumerate(capacities) if i == 0 or n / capacities[i-1] >= 1.3]
    ax.set_xticks(ticks, [str(n) for n in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    if anchors:
        ax.set_title("Open markers: historical anchors with automatic KV sizing")
    for fmt in ("png", "pdf"):
        fig.savefig(root/f"decode_vs_capacity.{fmt}", dpi=180)
    plt.close(fig)


def main(root):
    manifest = json.loads((root / "manifest.json").read_text())
    stopped = root / "sweep_stopped.json"
    anchors = {}
    if stopped.exists():
        origin = json.loads(stopped.read_text())["historic_anchors"]
        with (root / origin / "comparison.csv").open() as f:
            for row in csv.DictReader(f):
                n = int(row["slots"])
                if n not in (8, 64) or row["policy"] not in POLICIES:
                    continue
                anchors.setdefault(n, {})[row["policy"]] = {
                    k: float(row[k]) for k in ("mean_decode_ms_per_token", "vs_demand_pct")}
    results, tests, failures = {}, {}, {}
    folders = [p for p in root.glob("slots*") if p.is_dir() and p.name[5:].isdigit()]
    for folder in sorted(folders, key=lambda f: int(f.name[5:])):
        n = int(folder.name[5:])
        if (folder / "complete.json").exists():
            results[n], tests[n] = inspect_capacity(root, folder, manifest)
        elif (folder / "failure.json").exists() and not (stopped.exists() and n == 8):
            failures[n] = json.loads((folder / "failure.json").read_text())["traceback"]
    if results:
        flat = [row for group in results.values() for row in group.values()]
        with (root / "comparison.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        plot(root, results, anchors)
    (root / "summary.json").write_text(json.dumps(dict(results=results, paired=tests, failures=failures,
        historical_anchors=anchors), indent=2)+"\n")
    complete = (root / "sweep_complete.json").exists()
    lines = ["# Live union predictor sweep by global expert-cache capacity", "",
             f"Status: {'finalized with four completed fixed-KV capacities' if stopped.exists() else 'completed' if complete else 'in progress'}. {60*len(results)} validated timed requests "
             f"with {1440*len(results):,} emitted tokens across {len(results)} completed capacities.", ""]
    if results:
        best = min((r for group in results.values() for r in group.values()),
                   key=lambda r: r["mean_decode_ms_per_token"])
        lines += [f"Largest stable capacity measured: **{max(results):,} global slots**. "
                  "Stability requires all 60 timed requests and 20 correctness requests to pass.", "",
                  f"Lowest measured decode latency: **{best['mean_decode_ms_per_token']:.3f} ms/token** "
                  f"for {best['policy']} at **{best['slots']} slots**.", ""]
    lines += [
        "The L40S runs the pinned vLLM runtime, BF16 Qwen3-30B-A3B and the AngelSlim EAGLE-3 drafter "
        "with two proposals. Only demand-only/LRU and the frozen union_residual_rankloss checkpoint "
        "are evaluated. All predictor allocations are kept matched across runs. Target execution is eager "
        "and the predictor uses CUDA Graph replay. Prefetch remains 8 per layer with four-layer lookahead.", "",
        "The earlier anchors used automatic KV sizing and allocated 199,760 tokens at 8 slots and "
        "194,496 at 64 slots. The fixed-KV protocol uses 194,496 tokens at every capacity. "
        "The 9 MiB slot size counts the three BF16 expert weight matrices. Device memory peaks "
        "are sampled by nvidia-smi every 500 ms from startup through shutdown. Exact Torch allocator peaks "
        "are recorded separately and exclude some runtime allocations. The 18.18 GiB fixed KV pool includes "
        "the target and drafter. The device peak includes the expert pool, KV pool, model, predictor graphs, "
        "workspace buffers and allocator overhead.", "",
        "Each policy uses the same ten prompts and three repetitions, 24 emitted tokens, greedy decoding, "
        "batch size one, cold expert/prefix caches and one warm-up per policy. Order alternates and reverses "
        "across repetitions. Diagnostics occur separately. Generated IDs and speculation counts are checked "
        "on every timed run. Native expert routes and sampled/accepted decisions are checked in diagnostics.", "",
        "Decode excludes the first emission. Negative paired latency changes favor union. "
        "Intervals use 4,000 whole-prompt bootstrap resamples retaining all three repetitions.", "",
        "| Global slots | Demand decode ms/token | Union decode ms/token | Union change (95% CI) | Demand / union request ms | Demand / union TTFT ms | Cache MiB | Peak GPU MiB |",
        "|---:|---:|---:|---|---:|---:|---:|---:|"]
    for n, result in results.items():
        a, b = (result[p] for p in POLICIES)
        pair = tests[n]["decode"]
        lo, hi = pair["ci95_pct"]
        lines.append(f"| {n} | {a['mean_decode_ms_per_token']:.3f} | {b['mean_decode_ms_per_token']:.3f} | "
                     f"{pair['change_pct']:+.2f}% [{lo:+.2f}%, {hi:+.2f}%] | "
                     f"{a['mean_request_ms']:.1f} / {b['mean_request_ms']:.1f} | "
                     f"{a['mean_ttft_ms']:.1f} / {b['mean_ttft_ms']:.1f} | {a['cache_allocated_bytes']/2**20:.0f} | "
                     f"{a['device_sampled_peak_mib'] or '—'} |")
    if results:
        largest = results[max(results)]["demand"]
        peak, total = largest["device_sampled_peak_mib"], largest["device_total_mib"]
        if peak and total:
            pools = (largest["cache_allocated_bytes"] + largest["kv_allocated_bytes"])/2**20
            lines += ["", f"The largest completed budget had {total-peak:,} MiB of sampled device headroom. "
                      f"Expert and KV payloads account for {pools:,.0f} MiB, with {peak-pools:,.0f} MiB of "
                      "the sampled peak above those payloads."]
    lines += ["", "## Capacity effects", ""]
    for n, result in results.items():
        a, b = (result[p] for p in POLICIES)
        stats = tests[n]["decode"]
        lo, hi = stats["ci95_pct"]
        winner = "inconclusive" if lo <= 0 <= hi else ("union faster" if hi < 0 else "demand faster")
        request, ttft = tests[n]["request"], tests[n]["ttft"]
        lines += [f"- **{n} slots ({winner}).** Union changes complete-request time by "
                  f"{request['change_pct']:+.2f}% and TTFT by {ttft['change_pct']:+.2f}%. "
                  f"Demand and union transfer {a['h2d_bytes']/2**30:.2f} and {b['h2d_bytes']/2**30:.2f} GiB/request. "
                  f"Union leaves {b['unused_prefetch_bytes']/2**30:.2f} GiB unused. "
                  f"Demand and union average {a['mean_evictions']:.0f} and {b['mean_evictions']:.0f} evictions, "
                  f"with {100*a['ready_at_acquire_count']/max(1,a['acquire_count']):.1f}% and "
                  f"{100*b['ready_at_acquire_count']/max(1,b['acquire_count']):.1f}% ready at acquisition. "
                  f"Planning/control averages {a['scheduler_planning_control_ms']:.1f} and "
                  f"{b['scheduler_planning_control_ms']:.1f} ms/request. Measured "
                  f"victim selection takes {a['mean_victim_selection_ms']:.1f} and "
                  f"{b['mean_victim_selection_ms']:.1f} ms/request."]
    ordered = list(results)
    cross = [(a, b) for a, b in zip(ordered, ordered[1:])
             if tests[a]["decode"]["change_pct"] * tests[b]["decode"]["change_pct"] < 0]
    if len(ordered) > 1:
        lines += ["", "Adjacent point-estimate sign changes: " +
                  (", ".join(f"{a}–{b}" for a, b in cross) if cross else "none") +
                  ". Check the intervals above before interpreting any sign change as a crossover."]
        winners = [(n, "union" if hi < 0 else "demand") for n in ordered
                   for lo, hi in [tests[n]["decode"]["ci95_pct"]] if hi < 0 or lo > 0]
        brackets = [f"{a}–{b}" for (a, p), (b, q) in zip(winners, winners[1:]) if p != q]
        if brackets:
            lines += ["", "Opposite statistically resolved winners bracket a change between " +
                      " and ".join(brackets) + " slots on this workload. Exact transition points "
                      "within those intervals are unresolved."]
    if results:
        lines += ["", "![Decode latency versus global slot count](decode_vs_capacity.png)"]
    if anchors:
        lines += ["", "## Historical anchors", "",
                  "The fixed-KV 8-slot rerun was stopped before its timing matrix completed. The 64-slot "
                  "rerun and intermediate crossover runs were left unrun when the study was finalized. "
                  "Partial runs are preserved and excluded from summary statistics. The original anchors "
                  "use the same GPU, checkpoints, workload and inference settings apart from automatic KV "
                  "sizing. Open markers provide historical context. They are excluded from the fixed-KV "
                  "CSV, the fastest-configuration ranking, and crossover inference.", "",
                  "| Slots | Demand ms/token | Union ms/token | Paired union change |",
                  "|---:|---:|---:|---:|"]
        for n, a in anchors.items():
            d, u = (a[p] for p in POLICIES)
            lines += [f"| {n} | {d['mean_decode_ms_per_token']:.3f} | "
                      f"{u['mean_decode_ms_per_token']:.3f} | {u['vs_demand_pct']:+.2f}% |"]
        lines += ["", "The fixed-KV sweep resolves a union win at 256 and a demand win at 992. "
                  "The 512-slot interval spans zero, so the crossover cannot be localized more precisely.",
                  "[Original benchmark report](../live_predictors_20261128_v2/report.md)"]
    lines += ["", "Transfer counters cover whole requests. The existing harness does not partition demand H2D by "
              "prefill and decode. Readiness and event wait brackets are diagnostic measurements. "
              "GPU wait brackets can include gaps on the CPU. Overhead and transfer counters can overlap.", "",
              "## Allocation or execution failures", ""]
    for n, failure in failures.items():
        log = root / f"slots{n}.log"
        kernel_limit = "padded_num_experts must be less than 1024"
        if log.exists() and kernel_limit in log.read_text():
            peak, _ = memory_peak(root, n)
            lines += [f"- **{n}** failed during vLLM's startup profile with `{kernel_limit}`. "
                      f"The BF16 execution bridge passes the global slot count as the expert count to this kernel. "
                      f"The device reached {peak:,} MiB during the failed startup. No latency was measured. "
                      f"See [startup log](slots{n}.log)."]
        else:
            lines += [f"- **{n}**: {failure.rstrip().splitlines()[-1]}. "
                      f"See [failure record](slots{n}/failure.json)."]
    if not failures:
        lines += ["None recorded."]
    lines += ["", "## Reproduce", "", "Run from the repository root with an unused output directory.", "",
              "```bash",
              "export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4",
              ".venv-residency/bin/python -m residency.live_predictor_benchmark --prepare --capacity-sweep --output-dir experiments/union_sweep_REPRO",
              ".venv-residency/bin/python scripts/run_union_capacity.py experiments/union_sweep_REPRO",
              ".venv-residency/bin/python scripts/analyze_union_capacity.py experiments/union_sweep_REPRO",
              "```", "", "Per-attempt stdout, raw request rows, verified measured rows, GPU samples, "
              "checkpoint hashes, and source snapshots are stored with this report."]
    (root / "report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
