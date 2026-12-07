"""Figures for the final presentation.

Run from the repository root (CPU only, about a minute; needs matplotlib and numpy):
    python figures/make_figures.py

Inputs: the merged VPR dataset (cs2430-experiments/), experiments/ (SPICE runs,
predictor scaling study), reports/midterm/figures/ and bottleneck_study/.

Every number comes from a file in this repository or experiments/; hard-coded
numbers name the table they were copied from.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
EXP = ROOT / "experiments"
DATASET = ROOT / "cs2430-experiments/experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz"
BOTTLENECK = ROOT / "bottleneck_study"

# Palette (validated categorical slots: blue, orange, aqua) + neutrals.
OURS = "#257de0"      # VPR heads (Ridge / MLP)
OURS_LIGHT = "#84b9f3"
SPICE = "#f47230"     # SPICE
SPICE_LIGHT = "#f9b38f"
ORACLE = "#00a383"    # perfect knowledge (reference)
BASE = "#9aa0a8"      # other baselines
INK = "#1b2433"
INK2 = "#5a6472"
GRID = "#e3e1db"
BG = "#fbfaf7"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "axes.edgecolor": "#c9c6bf",
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 14,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "savefig.dpi": 200,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def bar_labels(ax, bars, fmt="{:.3f}", dy=0.004, size=13):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=size, color=INK)


# ---------------------------------------------------------------- diagrams

def box(ax, x, y, w, h, title, body="", fc="#ffffff", ec="#c9c6bf", tc=INK, size=15, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.5))
    if body:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=size, weight="bold" if bold else "normal", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=size - 2, color=INK2 if tc == INK else tc, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=size, weight="bold" if bold else "normal", color=tc)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=18,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def blank(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def diagram_offloading():
    """Why offloading: GPU memory vs. model weights, and the per-layer stall."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    gib_experts = 6144 * 9437184 / 2**30          # 54.0 GiB of routed experts
    gib_total = 30.5e9 * 2 / 2**30                # 30.5B parameters in BF16 (model card)
    gib_rest = gib_total - gib_experts
    gpu = 44.4                                     # what CUDA reports for the L40S
    ax.barh([1], [gib_experts], color=OURS, height=0.5, label="Routed experts (6,144 × 9 MiB)")
    ax.barh([1], [gib_rest], left=[gib_experts], color=OURS_LIGHT, height=0.5,
            label="Everything else (attention, embeddings, …)")
    ax.barh([0], [gpu], color=BASE, height=0.5)
    ax.set_yticks([0, 1], ["L40S GPU memory", "Qwen3-30B-A3B (BF16)"])
    ax.set_xlabel("GiB")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.text(gib_total + 0.8, 1, f"{gib_total:.0f} GiB", va="center", fontsize=15, weight="bold")
    ax.text(gpu + 0.8, 0, f"{gpu:.1f} GiB, before KV cache and activations", va="center", fontsize=15)
    ax.set_xlim(0, 80)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2)
    save(fig, "01_memory_gap")


def diagram_two_signals():
    """Where VPR and SPICE get their prediction, on one verification pass."""
    fig, ax = blank(14, 5.6, (0, 14), (0, 5.6))
    # draft
    box(ax, 0.2, 2.2, 2.4, 1.3, "EAGLE-3 draft", "proposes 2 tokens", fc="#eef4fc", ec=OURS)
    # verify pass: 48 layer cells
    x0, w = 3.4, 10.2
    ax.text(x0, 3.95, "Target verification pass: 3 positions (last accepted token + 2 drafts) × 48 MoE layers",
            fontsize=15, weight="bold", va="bottom")
    n = 48
    cw = w / n
    for i in range(n):
        fc = SPICE_LIGHT if i == 20 else "#ffffff"
        ax.add_patch(plt.Rectangle((x0 + i * cw, 2.2), cw * 0.86, 1.3, fc=fc, ec="#c9c6bf", lw=1))
    ax.text(x0, 2.05, "layer 1", fontsize=13, color=INK2, va="top")
    ax.text(x0 + w, 2.05, "layer 48", fontsize=13, color=INK2, va="top", ha="right")
    arrow(ax, 2.6, 2.85, x0 - 0.05, 2.85)
    # VPR bracket: before the pass, all 48 layers
    ax.add_patch(plt.Rectangle((x0, 4.55), w - cw * 0.14, 0.18, fc=OURS, ec="none"))
    ax.text(x0, 4.85, "VPR (ours): one prediction for all 48 layers, made before the pass starts",
            fontsize=15, color=OURS, weight="bold", va="bottom")
    arrow(ax, 1.4, 3.55, x0 - 0.05, 4.62, color=OURS, rad=-0.25)
    # SPICE: at layer a, predicts a+1..a+6
    a = 20
    xa = x0 + a * cw + cw * 0.43
    ax.add_patch(plt.Rectangle((x0 + (a + 1) * cw, 1.2), 6 * cw - cw * 0.14, 0.18, fc=SPICE, ec="none"))
    for k in range(a + 1, a + 7):
        ax.add_patch(plt.Rectangle((x0 + k * cw, 2.2), cw * 0.86, 1.3, fc="#fde6d9", ec="#c9c6bf", lw=1))
    arrow(ax, xa, 2.15, x0 + (a + 1) * cw, 1.42, color=SPICE, rad=0.3)
    ax.text(x0 + (a + 7) * cw + 0.15, 1.29,
            "SPICE: inside the pass, layer a's real state predicts layers a+1 … a+6;\nrepeated at every layer",
            fontsize=15, color="#c4501a", weight="bold", va="center")
    ax.text(xa, 3.62, "a", ha="center", fontsize=14, color="#c4501a", weight="bold")
    save(fig, "02_vpr_vs_spice_signal")


def diagram_system():
    fig, ax = blank(14, 6.4, (0, 14), (0, 6.4))
    g = "#eef4fc"
    box(ax, 0.2, 4.6, 3.5, 1.5, "EAGLE-3 draft", "two 2,048-dim hidden states", fc=g, ec=OURS, size=14)
    box(ax, 4.4, 4.6, 3.5, 1.5, "Predictor (Ridge / MLP)", "48 × 128 expert scores", fc=g, ec=OURS, size=14)
    box(ax, 8.6, 4.6, 3.5, 1.5, "Mailbox", "keyed by proposal identity", fc=g, ec=OURS, size=14)
    arrow(ax, 3.7, 5.35, 4.4, 5.35)
    arrow(ax, 7.9, 5.35, 8.6, 5.35)
    box(ax, 0.2, 0.9, 3.6, 2.6, "Target verification pass", "3 positions × 48 MoE layers\nrouting unchanged", fc="#ffffff", size=14)
    ax.add_patch(FancyBboxPatch((7.3, 0.7), 6.5, 3.05, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec="#b9b5ad", lw=1.5, ls=(0, (5, 4))))
    ax.text(7.45, 0.85, "GPU expert cache", fontsize=14, color=INK2, va="bottom", style="italic")
    box(ax, 7.6, 1.75, 3.0, 1.7, "Scheduler", "protect top-8 per layer,\n4 layers ahead", fc="#ffffff", size=14)
    box(ax, 11.0, 1.75, 2.6, 1.7, "Slot pool", "S experts on GPU", fc="#ffffff", size=14)
    arrow(ax, 10.6, 2.6, 11.0, 2.6)
    arrow(ax, 10.35, 4.6, 9.6, 3.47, color=OURS)
    ax.text(10.25, 4.12, "consumed once, at pass start", fontsize=13, color=OURS, va="center")
    arrow(ax, 3.8, 2.75, 7.6, 2.75)
    ax.text(5.7, 2.9, "routed expert IDs", fontsize=13, ha="center", color=INK2)
    arrow(ax, 7.6, 1.5, 3.8, 1.5)
    ax.text(5.7, 1.62, "slot IDs (kernel reads slots)", fontsize=13, ha="center", color=INK2)
    box(ax, 9.9, -0.35, 3.9, 0.6, "Host RAM: all 6,144 experts", fc="#fdf2e0", ec="#e0b96a", size=13)
    arrow(ax, 12.3, 0.27, 12.3, 1.75, color=SPICE, lw=2.5)
    ax.text(12.4, 1.05, "PCIe copy,\n≈0.7 ms each", fontsize=13, color="#c4501a", va="center")
    ax.set_ylim(-0.5, 6.4)
    save(fig, "05_system_design")


def diagram_spice():
    fig, ax = blank(14, 4.6, (0, 14), (0, 4.6))
    box(ax, 0.1, 1.5, 2.1, 1.5, "True state h", "entering layer a\n(after a has routed)", fc="#fde6d9", ec=SPICE, size=14)
    xs = [2.9, 6.6, 10.3]
    for i, x in enumerate(xs):
        ax.add_patch(FancyBboxPatch((x, 0.65), 3.2, 3.3, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="#ffffff", ec="#c9c6bf", lw=1.5))
        ax.text(x + 1.6, 3.7, f"predicted layer a+{i + 1}" if i < 2 else "… up to a+6", ha="center",
                fontsize=14, weight="bold")
        box(ax, x + 0.2, 2.55, 2.8, 0.8, "real attention (frozen)", fc="#f3f2ee", size=13, bold=False)
        box(ax, x + 0.2, 1.6, 2.8, 0.8, "real router (frozen): top-8", fc="#f3f2ee", size=12, bold=False)
        box(ax, x + 0.2, 0.75, 2.8, 0.7, "rank-16 stand-in experts", fc="#fde6d9", ec=SPICE, size=13, bold=False)
    arrow(ax, 2.2, 2.25, 2.9, 2.25)
    arrow(ax, 6.1, 2.25, 6.6, 2.25)
    arrow(ax, 9.8, 2.25, 10.3, 2.25)
    ax.text(7.0, 0.25, "Stop early when confidence (probability mass on the top 8) < τ.   Trained part: stand-ins + a small routing-history GRU.",
            ha="center", fontsize=13, color=INK2)
    save(fig, "16_spice_architecture")


# ---------------------------------------------------------------- dataset figures

def dataset_figures():
    d = np.load(DATASET)
    Y = d["Y"]                      # (n, 48, 128) union of experts per pass and layer
    splits = d["splits"]
    per_layer = Y.sum(axis=2)       # distinct experts per (pass, layer)
    vals, counts = np.unique(per_layer, return_counts=True)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(vals, counts / counts.sum(), color=OURS, width=0.8)
    ax.axvline(8.5, color=INK, lw=1.5)
    mean = per_layer.mean()
    ax.set_ylim(0, 0.17)
    ax.text(8.8, 0.163, "← a top-8 guess\n   covers at most 8", ha="left", va="top", fontsize=14)
    ax.text(19.6, 0.163, f"mean {mean:.1f} distinct\nexperts per layer", va="top", fontsize=14,
            weight="bold")
    ax.set_xlabel("Distinct experts one verification pass needs in one layer (3 tokens × top-8)")
    ax.set_ylabel("Share of (pass, layer)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(7, 25)
    save(fig, "03_experts_per_layer")

    # Popularity: how much of the demand do the N most used experts cover (training split)?
    train = splits == "train"
    use = Y[train].sum(axis=0, dtype=np.int64).ravel()
    order = np.sort(use)[::-1]
    cover = np.cumsum(order) / order.sum()
    n = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(n / 6144 * 100, cover * 100, color=OURS, lw=2.5, label="Most-used experts first")
    ax.plot([0, 100], [0, 100], color=BASE, lw=1.5, label="Every expert equally used")
    for slots in (768, 2976):
        c = cover[slots - 1] * 100
        ax.plot([slots / 61.44], [c], "o", color=INK, ms=8)
        ax.text(slots / 61.44 + 1.5, c - 6, f"{slots:,} slots: {c:.0f}% of uses", fontsize=14)
    ax.set_xlabel("Share of the 6,144 experts kept on the GPU (%)")
    ax.set_ylabel("Share of expert uses covered (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    save(fig, "04_popularity_coverage")
    return float(mean)


# ---------------------------------------------------------------- offline prediction

def offline_figures():
    pred = {(r["predictor"], r["horizon"]): r for r in read_csv(EXP / "spice_phase2_validation_v1/prediction.csv")
            if r["layers"] == "6-47"}
    frozen = {r["horizon"]: r for r in read_csv(EXP / "spice_phase2_frozen_validation_v1/prediction.csv")
              if r["layers"] == "6-47" and r["predictor"] == "spice"}
    r8 = lambda k, h="": float(pred[(k, h)]["recall8"])
    items = [
        ("Random", 8 / 128, BASE),
        ("Most popular\nper layer", r8("prior"), BASE),
        ("Previous\npass", r8("previous_pass"), BASE),
        ("SPICE-style,\nrouting only", r8("spice_transition", "1"), SPICE_LIGHT),
        ("MLP\n(ours)", r8("mlp"), OURS),
        ("Ridge\n(ours)", r8("ridge"), OURS),
        ("SPICE\n(1 layer ahead)", r8("spice", "1"), SPICE),
        ("Oracle\n(true top-8)", r8("oracle"), ORACLE),
    ]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    bars = ax.bar([i[0] for i in items], [i[1] for i in items], color=[i[2] for i in items], width=0.62)
    bar_labels(ax, bars, "{:.2f}", 0.008, 14)
    ax.set_ylabel("Recall@8 (validation, layers 6–47)")
    ax.set_ylim(0, 0.58)
    ax.tick_params(axis="x", labelsize=13)
    save(fig, "06_offline_recall")

    # Recall vs. horizon for target-side predictors.
    hs = range(1, 7)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axhline(r8("oracle"), color=ORACLE, lw=2, label=f"Oracle {r8('oracle'):.3f}")
    ax.plot(hs, [r8("spice", str(h)) for h in hs], "o-", color=SPICE, lw=2.5, ms=9, label="SPICE, trained")
    ax.plot(hs, [float(frozen[str(h)]["recall8"]) for h in hs], "s--", color=SPICE, lw=1.8, ms=8,
            mfc=BG, label="SPICE, trained parts off")
    ax.plot(hs, [r8("spice_transition", str(h)) for h in hs], "^-", color=SPICE_LIGHT, lw=2, ms=9,
            label="SPICE-style, routing only")
    ax.axhline(r8("ridge"), color=OURS, lw=2.5, label=f"Ridge (ours, before the pass) {r8('ridge'):.3f}")
    ax.set_xlabel("Layers ahead of the anchor layer")
    ax.set_ylabel("Recall@8 (validation)")
    ax.set_ylim(0.36, 0.52)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=13)
    save(fig, "17_spice_recall_by_horizon")

    # Per-layer accuracy of Ridge vs oracle (test split, frozen heads).
    test = json.load(open(EXP / "vpr_prediction_scaling_20261106_v2/test_results.json"))
    layers = test["ridge"]["metrics"]["layers"]
    occ = [l["occurrence8"] for l in layers]
    orc = [l["oracle_occurrence8"] for l in layers]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(1, 49)
    ax.fill_between(x, occ, orc, color=ORACLE, alpha=0.12, lw=0)
    ax.plot(x, orc, color=ORACLE, lw=2.5, label="Oracle (true top-8)")
    ax.plot(x, occ, color=OURS, lw=2.5, label="Ridge from draft states")
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("Occurrence@8 (test)")
    ax.set_ylim(0.3, 0.75)
    ax.set_xlim(1, 48)
    ax.legend(loc="lower right")
    save(fig, "07_accuracy_by_layer")

    # Training data scaling.
    comp = read_csv(EXP / "vpr_prediction_scaling_20261106_v2/comparison.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for head, color, mk in (("ridge", OURS, "o"), ("mlp", OURS_LIGHT, "s")):
        rows = [r for r in comp if r["head"] == head]
        ax.plot([int(r["requests"]) for r in rows], [float(r["recall8"]) for r in rows], mk + "-",
                color=color, lw=2.5, ms=9, label=head.upper() if head == "mlp" else "Ridge")
    ax.set_xlabel("Training requests")
    ax.set_ylabel("Recall@8 (validation)")
    ax.set_ylim(0.40, 0.45)
    ax.set_xticks([350, 500, 1000, 1463])
    ax.legend(loc="lower right")
    save(fig, "08_training_data_scaling")


# ---------------------------------------------------------------- live system (midterm)

def midterm_figures():
    base = ROOT / "reports/midterm/figures"
    fit = json.load(open(base / "latency_load_fit.json"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, slots in zip(axes, ("64", "8")):
        rows = [l.split() for l in open(base / f"scatter{slots}.dat").read().strip().splitlines()[1:]]
        loads = np.array([float(r[0]) for r in rows])
        lat = np.array([float(r[1]) for r in rows])
        mode = [r[2] for r in rows]
        col = {"demand": INK, "oracle": ORACLE, "belady": ORACLE}
        ax.scatter(loads, lat, s=22, c=[col.get(m, OURS) for m in mode], alpha=0.75, lw=0)
        f = fit[slots]
        xs = np.linspace(loads.min(), loads.max(), 10)
        ax.plot(xs, f["intercept_s"] + f["slope_ms_per_load"] * xs, color=INK2, lw=1.5)
        ax.set_title(f"{slots} slots: {f['slope_ms_per_load']:.2f} ms per load, R² = {f['r2']:.3f}", fontsize=15)
        ax.set_xlabel("Expert loads per request (thousands)")
        ax.grid(axis="x")
    axes[0].set_ylabel("Request latency (s)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, ms=8) for c in (INK, OURS, ORACLE)]
    axes[1].legend(h, ["Demand", "Learned heads", "Oracles"], loc="lower right")
    save(fig, "09_latency_vs_loads")

    rows = [l.split() for l in open(base / "ratios.dat").read().strip().splitlines()[1:]]
    labels = ["Ridge\n350", "Ridge\n1463", "MLP\n1463", "Oracle", "Oracle\n+Belady"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (ci, slots) in zip(axes, ((2, "64"), (5, "8"))):
        v = np.array([float(r[ci]) for r in rows])
        lo = np.array([float(r[ci + 1]) for r in rows])
        hi = np.array([float(r[ci + 2]) for r in rows])
        colors = [OURS, OURS, OURS, ORACLE, ORACLE]
        x = np.arange(len(v))
        ax.bar(x, v - 1, bottom=1, color=colors, width=0.6)
        ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=5, lw=1.5)
        ax.axhline(1, color=INK, lw=1.5)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + (0.02 if vi > 1 else -0.02), f"{vi:.3f}", ha="center",
                    va="bottom" if vi > 1 else "top", fontsize=13)
        ax.set_xticks(x, labels, fontsize=13)
        ax.set_title(f"{slots} GPU slots", fontsize=15)
        ax.set_ylim(0.9, 1.12)
    axes[0].set_ylabel("Latency vs. demand loading\n(below 1 = faster)")
    save(fig, "10_midterm_live_latency")

    rows = [l.split() for l in open(base / "loads.dat").read().strip().splitlines()[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    names = ["Demand", "Ridge-350", "Ridge-1463", "MLP-1463", "Oracle", "Oracle+Belady"]
    short = ["Demand", "Ridge\n350", "Ridge\n1463", "MLP\n1463", "Oracle", "Oracle\n+Belady"]
    for ax, slots in zip(axes, ("64", "8")):
        rs = {r[2]: r for r in rows if r[1] == slots}
        m = np.array([float(rs[n][3]) for n in names])
        u = np.array([float(rs[n][4]) for n in names])
        w = np.array([float(rs[n][5]) for n in names])
        x = np.arange(len(names))
        ax.bar(x, m, color=INK2, width=0.62, label="Demand misses")
        ax.bar(x, u, bottom=m, color=OURS, width=0.62, label="Prefetches used")
        ax.bar(x, w, bottom=m + u, color=SPICE, width=0.62, label="Prefetches wasted")
        ax.set_xticks(x, short, fontsize=13)
        ax.set_title(f"{slots} GPU slots", fontsize=15)
    axes[0].set_ylabel("Expert loads per request (thousands)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.05, 1.22), ncol=3, fontsize=13)
    save(fig, "11_midterm_loads_breakdown")


# ---------------------------------------------------------------- capacity space (bottleneck study)

# Copied from docs/results/bottleneck_study.md, "Original runtime only ... Latency ratio to no head".
LOADED = dict(
    slots=[8, 32, 64, 128, 256, 512, 640, 768, 992, 1488, 1984, 2976, 3968],
    pct=[0.13, 0.52, 1.0, 2.1, 4.2, 8.3, 10.4, 12.5, 16.1, 24.2, 32.3, 48.4, 64.6],
    nohead=[48.75, 37.60, 36.27, 36.06, 36.06, 36.12, 35.56, 30.07, 21.35, 16.82, 13.45, 9.53, 8.19],
    mlp=[1.115, 1.457, 1.009, 0.990, 0.956, 0.879, 0.852, 0.928, 0.968, 0.983, 1.000, 1.039, 1.053],
    oracle=[1.024, 1.328, 0.941, 0.920, 0.882, 0.799, 0.766, 0.813, 0.920, 0.936, 0.959, 1.018, 1.052],
)


def capacity_figures():
    p = LOADED["pct"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(p, LOADED["nohead"], "o-", color=INK, lw=2.5, ms=8)
    ax.set_xscale("log")
    TK = [0.13, 1.0, 4.2, 12.5, 32.3, 64.6]
    ax.set_xticks(TK, [f"{v:g}%" for v in TK])
    ax.minorticks_off()
    ax.set_xlabel("Share of experts that fit in the GPU cache (log scale)")
    ax.set_ylabel("Latency, 96 tokens (s)")
    ax.set_ylim(0, 52)
    for s, pc, v in zip(LOADED["slots"], p, LOADED["nohead"]):
        if s in (8, 768, 3968):
            dx = {8: 1.15, 768: 1.12, 3968: 1.0}[s]
            ax.text(pc * dx, v + (4.5 if s == 3968 else 1.5), f"{s:,} slots: {v:.1f} s", ha="right" if s == 3968 else "left", fontsize=13)
    ax.grid(axis="x")
    save(fig, "12_latency_vs_cache_size")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    p2, orc, mlp = p[2:], LOADED["oracle"][2:], LOADED["mlp"][2:]
    ax.axhline(1, color=INK, lw=1.5)
    ax.plot(p2, orc, "s-", color=ORACLE, lw=2.5, ms=8, label="Oracle prefetch (perfect top-8)")
    ax.plot(p2, mlp, "o-", color=OURS, lw=2.5, ms=8, label="MLP head prefetch (ours)")
    ax.set_xscale("log")
    TK = [1.0, 2.1, 4.2, 8.3, 16.1, 32.3, 64.6]
    ax.set_xticks(TK, [f"{v:g}%" for v in TK])
    ax.minorticks_off()
    ax.set_xlabel("Share of experts that fit in the GPU cache (log scale)")
    ax.set_ylabel("Latency vs. no prediction\n(below 1 = faster)")
    ax.set_ylim(0.72, 1.1)
    ax.annotate("MLP best: 0.852 (−14.8%)\nat 640 slots", xy=(10.4, 0.852), xytext=(1.6, 0.77),
                fontsize=14, color=OURS, weight="bold", arrowprops=dict(arrowstyle="-", color=OURS))
    ax.axvspan(40, 75, color=SPICE, alpha=0.07, lw=0)
    ax.text(53, 0.76, "large cache:\nhost overhead\ndominates", ha="center", fontsize=13, color="#c4501a")
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, 1.0))
    ax.set_xlim(0.9, 75)
    ax.grid(axis="x")
    save(fig, "13_prefetch_gain_vs_cache_size")

    # Budget sweep (README "Prefetch budget").
    b = [1, 2, 4, 8, 12, 16]
    data = {"8.3% loaded (512 slots)": ([0.968, 0.939, 0.904, 0.880, 0.913, 0.988], [0.968, 0.934, 0.881, 0.800, 0.742, 0.722]),
            "12.5% loaded (768 slots)": ([0.978, 0.958, 0.932, 0.930, 0.967, 1.035], [0.980, 0.951, 0.900, 0.814, 0.749, 0.715])}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (title, (mlp, orc)) in zip(axes, data.items()):
        ax.axhline(1, color=INK, lw=1.5)
        ax.plot(b, orc, "s-", color=ORACLE, lw=2.5, ms=8, label="Oracle")
        ax.plot(b, mlp, "o-", color=OURS, lw=2.5, ms=8, label="MLP head")
        i = int(np.argmin(mlp))
        ax.annotate(f"best: {b[i]} per layer", (b[i], mlp[i]), xytext=(b[i] + 1.5, mlp[i] - 0.06),
                    fontsize=13, color=OURS, arrowprops=dict(arrowstyle="-", color=OURS))
        ax.set_title(title, fontsize=15)
        ax.set_xticks(b)
        ax.set_xlabel("Prefetch budget (experts per layer)")
    axes[0].set_ylabel("Latency vs. no prediction")
    axes[1].legend(loc="lower left")
    save(fig, "14_prefetch_budget")


def timeline_figures():
    rows = read_csv(BOTTLENECK / "step35_loaded_page/timeline_requests.csv")
    agg = defaultdict(lambda: defaultdict(float))
    cnt = defaultdict(int)
    for r in rows:
        if r.get("kept", "1") not in ("1", "True", "true"):
            continue
        k = (int(r["slots"]), r["mode"])
        cnt[k] += 1
        for f in ("latency_ms", "stall_ms", "management_ms", "predictor_ms", "base_ms",
                  "n_good", "n_good_late", "n_bad", "n_demand"):
            agg[k][f] += float(r[f] or 0)
    sizes = [64, 256, 768, 1984, 3968]
    modes = [("demand", "none"), ("new_mlp", "MLP")]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = []
    labels = []
    pos = 0
    parts = [("stall_ms", "Waiting for expert copies", SPICE), ("management_ms", "Cache management, prefetch dispatch, predictor", BASE),
             ("base_ms", "Model compute + everything else", INK2)]
    for s in sizes:
        for m, lab in modes:
            k = (s, m)
            bottom = 0
            for f, name, c in parts:
                v = agg[k][f] / cnt[k] / 1000
                if f == "management_ms":
                    v += agg[k]["predictor_ms"] / cnt[k] / 1000
                ax.bar(pos, v, bottom=bottom, color=c, width=0.8, label=name if (s == sizes[0] and m == "demand") else None)
                bottom += v
            ax.text(pos, bottom + 0.4, f"{bottom:.1f}", ha="center", fontsize=12)
            x.append(pos)
            labels.append(lab)
            pos += 1
        pos += 0.6
    ax.set_xticks(x, labels, fontsize=13)
    ax.set_ylim(0, 50)
    for i, s in enumerate(sizes):
        ax.text(x[2 * i] + 0.5, -7.0, f"{s:,} slots", ha="center", fontsize=14, color=INK, weight="bold")
    ax.set_ylabel("Seconds per request (96 tokens)")
    ax.legend(loc="upper right", fontsize=13)
    save(fig, "15_where_time_goes")

    # Fate of the MLP head's prefetches by cache size.
    sizes = [32, 64, 128, 256, 512, 768, 992, 1488, 1984, 2976, 3968]
    good, late, bad = [], [], []
    for s in sizes:
        a = agg[(s, "new_mlp")]
        tot = a["n_good"] + a["n_bad"]
        good.append((a["n_good"] - a["n_good_late"]) / tot)
        late.append(a["n_good_late"] / tot)
        bad.append(a["n_bad"] / tot)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    xi = np.arange(len(sizes))
    ax.bar(xi, np.add(good, late), color=OURS, width=0.7, label="Used before eviction")
    ax.bar(xi, bad, bottom=np.add(good, late), color=SPICE, width=0.7, label="Evicted or never used (wasted copy)")
    ax.set_xticks(xi, [f"{s:,}" for s in sizes], fontsize=13)
    ax.set_xlabel("GPU slots")
    ax.set_ylabel("Share of MLP prefetches")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower right", fontsize=13, ncol=2, bbox_to_anchor=(1, 1.0))
    save(fig, "15b_prefetch_fate")


# ---------------------------------------------------------------- SPICE comparison

def spice_figures():
    def res(path):
        out = {}
        for r in read_csv(path):
            key = (r["policy"], int(r["capacity"]))
            if r["policy"] in ("spice", "mlp+spice") and not (r["l_min"] == "1" and r["tau"] == "0.7"):
                continue
            out[key] = r
        return out
    p2 = res(EXP / "spice_phase2_validation_v1/residency.csv")
    eq = res(EXP / "spice_phase2_equalmem_validation_v1/residency.csv")
    ratio = lambda d, p, c: float(d[(p, c)]["model_ms_vs_demand"])

    groups = [("64 slots\n(576 MiB)", 64, 21), ("256 slots\n(2.25 GiB)", 256, 213)]
    series = [
        ("Previous pass", lambda c, e: ratio(p2, "previous_pass", c), BASE),
        ("Ridge (ours)", lambda c, e: ratio(p2, "ridge", c), OURS),
        ("MLP (ours)", lambda c, e: ratio(p2, "mlp", c), OURS_LIGHT),
        ("SPICE, same slot count", lambda c, e: ratio(p2, "spice", c), SPICE_LIGHT),
        ("SPICE, equal GPU memory", lambda c, e: ratio(eq, "spice", e), SPICE),
        ("Oracle", lambda c, e: ratio(p2, "oracle", c), ORACLE),
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.14
    for i, (name, f, color) in enumerate(series):
        xs = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * w
        vs = [f(c, e) for _, c, e in groups]
        ax.bar(xs, np.subtract(vs, 1), bottom=1, width=w * 0.92, color=color, label=name)
        for x_, v in zip(xs, vs):
            ax.text(x_, v + (0.006 if v > 1 else -0.006), f"{v:.3f}", ha="center",
                    va="bottom" if v > 1 else "top", fontsize=12)
    ax.axhline(1, color=INK, lw=1.5)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("Simulated copy time vs. no prediction\n(below 1 = faster)")
    ax.set_ylim(0.8, 1.2)
    # Provenance strip: which steps are real and which are simulated.
    steps = [("REAL", "Predictions: each model run on\nthe real Qwen3 states (GPU)", INK),
             ("SIMULATED", "Cache behaviour: recorded routing\nreplayed through our scheduler (CPU)", "#8a8f98"),
             ("SIMULATED", "Time: copy counts × per-copy cost\nmeasured in live midterm runs", "#8a8f98")]
    for i, (tag, text, color) in enumerate(steps):
        x0 = 0.0 + i * 0.34
        ax.text(x0, 1.20, tag, transform=ax.transAxes, fontsize=12, weight="bold", color="white",
                va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc=color, ec="none"))
        ax.text(x0, 1.02, text, transform=ax.transAxes, fontsize=13, color=INK, va="bottom", linespacing=1.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=13)
    save(fig, "18_spice_vs_vpr_replay")

    # Efficiency: misses avoided per prefetch vs. break-even.
    fig, ax = plt.subplots(figsize=(11, 4.6))
    pol = [("Previous pass", "previous_pass", BASE), ("SPICE-style,\nrouting only", None, SPICE_LIGHT),
           ("SPICE", "spice", SPICE), ("Ridge (ours)", "ridge", OURS), ("Oracle", "oracle", ORACLE)]
    p0 = res(EXP / "spice_phase0_validation_v1/residency.csv")
    for gi, c in enumerate((64, 256)):
        for i, (name, key, color) in enumerate(pol):
            d, k = (p0, "spice_transition") if key is None else (p2, key)
            v = float(d[(k, c)]["misses_avoided_per_prefetch"])
            x_ = gi + (i - 2) * 0.16
            ax.bar(x_, v, width=0.15, color=color, label=name.replace("\n", " ") if gi == 0 else None)
            ax.text(x_, v + 0.02, f"{v:.2f}", ha="center", fontsize=12)
    ax.axhline(0.88, color=INK, lw=1.5, label="Break-even (0.88)")
    ax.set_xticks([0, 1], ["64 slots", "256 slots"])
    ax.set_ylabel("Demand misses avoided\nper prefetch")
    ax.set_ylim(0, 1.45)
    ax.legend(loc="upper left", ncol=3, fontsize=13)
    save(fig, "19_prefetch_efficiency")

    # Sensitivity to prefetch cost (count-based model recomputed from the same counts).
    m64, s64 = 0.708850246389779, 0.6285593127891508   # midterm 64-slot fit
    def model(d, p, c, frac):
        r, dem = d[(p, c)], d[("demand", c)]
        return (m64 * float(r["mandatory_loads"]) + frac * s64 * float(r["speculative_loads"])) / (m64 * float(dem["mandatory_loads"]))
    fr = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, c in zip(axes, (64, 256)):
        ax.plot(fr, [model(p2, "ridge", c, f) for f in fr], color=OURS, lw=2.5, label="Ridge (ours)")
        ax.plot(fr, [model(p2, "spice", c, f) for f in fr], color=SPICE, lw=2.5, label="SPICE")
        ax.plot(fr, [model(p0, "spice_transition", c, f) for f in fr], color=SPICE_LIGHT, lw=2, ls="--", label="SPICE-style, routing only")
        ax.plot(fr, [model(p2, "oracle", c, f) for f in fr], color=ORACLE, lw=2, label="Oracle")
        ax.axhline(1, color=INK, lw=1.2)
        ax.axvline(s64 / m64, color=INK2, lw=1, ls=":")
        ax.set_title(f"{c} slots", fontsize=15)
        ax.set_xlabel("Cost of a prefetch, as a fraction of a miss")
        ax.grid(axis="x")
    axes[0].text(s64 / m64 - 0.02, 1.15, "measured\ncost 0.89", ha="right", va="center", fontsize=13, color=INK2)
    axes[0].set_ylabel("Modeled time vs. demand")
    axes[1].legend(loc="upper left", fontsize=13)
    save(fig, "20_prefetch_cost_sensitivity")

    # SPICE training curve.
    hist = json.load(open(EXP / "spice_instance_artifacts_v1/spice_draft_v1/history.json"))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    steps = [h["step"] for h in hist]
    ax.plot(steps, [h["mean_recall8"] for h in hist], "o-", color=SPICE, lw=2.5, ms=7, label="SPICE, validation sample")
    ax.axhline(0.4908, color=SPICE, lw=1, ls=":")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mean Recall@8, 1–6 layers ahead")
    ax.set_ylim(0.45, 0.52)
    ax.text(steps[-1], 0.4925, "flat from step 1,000", ha="right", va="bottom", fontsize=13, color=INK2)
    save(fig, "21_spice_training_curve")

    # Routing agreement of our recomputation vs vLLM.
    rc = json.load(open(EXP / "spice_instance_artifacts_v1/spice_states_v1/routing_check.json"))
    L = rc["layers"]
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot([l["layer"] + 1 for l in L], [l["mean_overlap"] for l in L], color=SPICE, lw=2.5, label="Share of the 8 experts that match")
    ax.plot([l["layer"] + 1 for l in L], [l["exact_set_fraction"] for l in L], color=SPICE_LIGHT, lw=2.5, label="Tokens with all 8 matching")
    ax.set_xlabel("MoE layer"); ax.set_ylabel("Agreement with vLLM")
    ax.set_ylim(0.75, 1.0); ax.set_xlim(1, 48)
    ax.legend(loc="lower left")
    save(fig, "22_routing_agreement")


# ---------------------------------------------------------------- other levers (bottleneck study)

def lever_figures():
    # Speculation depth (README "Speculation depth" table), demand loading, ratio to depth 2.
    slots = ["768", "992", "1,984", "2,976"]
    d = {"Depth 1": [0.903, 0.908, 0.972, 1.060], "Depth 2 (default)": [1, 1, 1, 1], "Depth 3": [1.108, 1.105, 1.065, 0.999]}
    fig, ax = plt.subplots(figsize=(10, 4.4))
    cols = [OURS_LIGHT, INK2, OURS]
    for i, (k, v) in enumerate(d.items()):
        xs = np.arange(4) + (i - 1) * 0.25
        ax.bar(xs, np.subtract(v, 1), bottom=1, width=0.23, color=cols[i], label=k)
    ax.axhline(1, color=INK, lw=1.5)
    ax.set_xticks(range(4), [f"{s} slots" for s in slots])
    ax.set_ylabel("Latency vs. depth 2")
    ax.set_ylim(0.88, 1.13)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "23_speculation_depth")

    # Stacked runtime changes (README "Stacked changes" table), 768 and 2,976 slots.
    steps = ["Original", "+ smarter\neviction", "+ host\nfixes", "+ next-pass\nhead", "+ paced\nprefetch"]
    v768 = [30.07, 22.65, 19.79, 19.02, 18.00]
    v2976 = [9.42, 9.44, 7.61, 7.92, 7.94]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, v, t in ((axes[0], v768, "768 slots (12.5%)"), (axes[1], v2976, "2,976 slots (48%)")):
        bars = ax.bar(range(5), v, color=[INK2, BASE, BASE, OURS, OURS], width=0.65)
        bar_labels(ax, bars, "{:.1f} s", max(v) * 0.01, 12)
        ax.set_xticks(range(5), steps, fontsize=13)
        ax.set_title(t, fontsize=15)
    axes[0].set_ylabel("Latency, 96 tokens (s)")
    save(fig, "24_runtime_ladder")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    diagram_offloading()
    diagram_two_signals()
    diagram_system()
    diagram_spice()
    offline_figures()
    midterm_figures()
    capacity_figures()
    timeline_figures()
    spice_figures()
    lever_figures()
    m = dataset_figures()
    print("mean distinct experts per layer", m)
