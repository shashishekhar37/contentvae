"""Rebuild paper/figures/benchmark_comparison.{svg,png} from results/benchmarks/all_datasets_summary.json.

Bars show the mean NDCG@10 over split seeds; error bars show the sample standard deviation.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUMMARY = os.path.join(ROOT, "results", "benchmarks", "all_datasets_summary.json")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = [
    ("citeulike", "CiteULike-a"),
    ("movielens_100k", "MovieLens 100K"),
    ("movielens_1m", "MovieLens 1M"),
    ("amazon_clothing", "Amazon Clothing"),
]
OURS = "#0f766e"


def stat(d, ds, split, model):
    m = d[ds][split][model]["NDCG@10"]
    return m["mean"], m["std"]


def best_of(d, ds, split, models):
    return max((stat(d, ds, split, m) for m in models), key=lambda x: x[0])


def panel(ax, d, split, series, title, ymax):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(DATASETS))
    for j, (label, color, getter, is_ours) in enumerate(series):
        vals = [getter(d, ds) for ds, _ in DATASETS]
        means = [v[0] for v in vals]
        stds = [v[1] for v in vals]
        pos = x - 0.4 + width * (j + 0.5)
        ax.bar(
            pos, means, width * 0.92, yerr=stds, capsize=2.5, color=color, label=label,
            edgecolor="#111827" if is_ours else "none", linewidth=0.8 if is_ours else 0,
            error_kw={"elinewidth": 0.9, "ecolor": "#374151"},
        )
        if is_ours:
            for p, m, s in zip(pos, means, stds):
                ax.text(p, m + s + ymax * 0.012, f"{m:.3f}", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold", color=OURS)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in DATASETS], fontsize=10)
    ax.set_ylabel("NDCG@10", fontsize=11, fontweight="bold")
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="upper left")


def main():
    with open(SUMMARY) as f:
        d = json.load(f)
    seeds = len(d["citeulike"]["seeds"])

    warm = [
        ("BiVAECF-CAP", "#94a3b8", lambda d, ds: stat(d, ds, "warm", "BiVAECF_CAP"), False),
        ("AMR", "#cbd5e1", lambda d, ds: stat(d, ds, "warm", "AMR"), False),
        ("VAECF", "#60a5fa", lambda d, ds: stat(d, ds, "warm", "VAECF"), False),
        ("Best EASEᴿ (no clipping)", "#f59e0b",
         lambda d, ds: best_of(d, ds, "warm", ["EASE(l=500)", "EASE(auto-l)"]), False),
        ("ContentVAE, best mode (Ours)", OURS,
         lambda d, ds: best_of(d, ds, "warm", ["ContentVAE_hybrid", "ContentVAE_content"]), True),
    ]
    cold = [
        ("VBPR", "#cbd5e1", lambda d, ds: stat(d, ds, "cold", "VBPR"), False),
        ("AMR", "#94a3b8", lambda d, ds: stat(d, ds, "cold", "AMR"), False),
        ("ContentRidge", "#f59e0b", lambda d, ds: stat(d, ds, "cold", "ContentRidge"), False),
        ("ContentVAE_content (Ours)", OURS,
         lambda d, ds: stat(d, ds, "cold", "ContentVAE_content"), True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(20, 6.9))
    panel(axes[0], d, "warm", warm, f"(a) Warm-Start (80/20 RatioSplit, mean ± std over {seeds} seeds)", 0.40)
    panel(axes[1], d, "cold", cold, f"(b) Cold-Start (20% Unseen Items, mean ± std over {seeds} seeds)", 0.15)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"benchmark_comparison.{ext}"), dpi=112 if ext == "png" else None)
    print("Saved benchmark_comparison.svg/png")


if __name__ == "__main__":
    main()
