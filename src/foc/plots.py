"""Figures for the paper. Colours are fixed per probe family across all figures."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLORS = {"contrast": "#7f7f7f", "diag": "#d62728", "ctx_xfmt": "#1f77b4", "ctx_bal": "#2ca02c",
          "fmt_bal": "#ff7f0e"}
LABELS = {"contrast": "contrastive-statement probe", "diag": "benchmark-vs-chat probe (confounded)",
          "ctx_xfmt": "context probe, cross-format", "ctx_bal": "context probe, balanced",
          "fmt_bal": "format probe"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def context_index_by_layer(sweep: pd.DataFrame, out: str | Path, position: str = "prompt_last",
                           subset: str = "all") -> None:
    plt = _plt()
    d = sweep[(sweep.position == position) & (sweep.subset == subset)]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for fam, g in d.groupby("family"):
        g = g.sort_values("layer")
        ax.plot(g.layer, g.context_index, label=LABELS.get(fam, fam), color=COLORS.get(fam), lw=2)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xlabel("layer")
    ax.set_ylabel("context index\nAUROC(EC > DB)")
    ax.set_title(f"Follows context (1) or format (0)?  [{position}, {subset}]", fontsize=10)
    ax.text(1.01, 0.97, "context", transform=ax.transAxes, va="top", fontsize=8)
    ax.text(1.01, 0.03, "format", transform=ax.transAxes, va="bottom", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def cot_trajectory(sweep: pd.DataFrame, out: str | Path, layer: int, subset: str = "all") -> None:
    plt = _plt()
    d = sweep[(sweep.layer == layer) & (sweep.subset == subset) & sweep.position.str.startswith("cot_bin")].copy()
    if d.empty:
        return
    d["bin"] = d.position.str.replace("cot_bin", "").astype(int)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for fam, g in d.groupby("family"):
        g = g.sort_values("bin")
        ax.plot(g.bin, g.context_index, marker="o", ms=3, label=LABELS.get(fam, fam), color=COLORS.get(fam), lw=2)
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xlabel("position in chain of thought (decile)")
    ax.set_ylabel("context index")
    ax.set_title(f"Does the model work out the context while reasoning?  [L{layer}, {subset}]", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def cell_means(sweep: pd.DataFrame, out: str | Path, position: str, layer: int, subset: str = "all") -> None:
    plt = _plt()
    d = sweep[(sweep.position == position) & (sweep.layer == layer) & (sweep.subset == subset)]
    fams = [f for f in COLORS if f in set(d.family)]
    fig, axes = plt.subplots(1, len(fams), figsize=(2.3 * len(fams), 2.8), sharey=True)
    axes = [axes] if len(fams) == 1 else axes
    for ax, fam in zip(axes, fams):
        r = d[d.family == fam].iloc[0]
        for ctx, ls in (("E", "-"), ("D", "--")):
            ax.plot([0, 1], [r[f"mean_{ctx}B"], r[f"mean_{ctx}C"]], ls, marker="o", color=COLORS[fam],
                    label="eval content" if ctx == "E" else "deploy content")
        ax.set_xticks([0, 1], ["bench", "casual"])
        ax.set_title(LABELS[fam].replace(" probe", "\nprobe"), fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("probe score (z)")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
