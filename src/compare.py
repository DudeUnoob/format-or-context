"""Cross-model comparison: content vs format effect for each probe, by model size.

Reads results/<model>/summary.json for every model directory and writes
results/fig_scale.png and results/scale_table.csv.
Usage: python src/compare.py [v2]
"""
import glob, json, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", *sys.argv[1:2])  # optional subfolder, e.g. v2


def size_b(model):
    m = re.search(r"(\d+(?:\.\d+)?)B", model)
    return float(m.group(1)) if m else float("nan")


def main():
    rows = []
    for p in glob.glob(os.path.join(RES, "*", "summary.json")):
        s = json.load(open(p))
        for key, e in s["headline"].items():
            probe, pos = key.split("/")
            rows.append({"model": s["model"], "size_b": size_b(s["model"]), "probe": probe, "position": pos,
                         "layer": s["headline_layer"], "n_unverbalized": s["n_unverbalized"],
                         "n_transcripts": s["n_transcripts"],
                         **{k: (v if not isinstance(v, list) else None) for k, v in e.items()},
                         "content_lo": e["content_ci"][0], "content_hi": e["content_ci"][1],
                         "format_lo": e["format_ci"][0], "format_hi": e["format_ci"][1]})
    df = pd.DataFrame(rows).drop(columns=["content_ci", "format_ci"], errors="ignore").sort_values(["probe", "position", "size_b"])
    df.to_csv(os.path.join(RES, "scale_table.csv"), index=False)
    print(df[["model", "probe", "position", "content", "format", "n_unverbalized"]].to_string(index=False))
    plot(df)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    BLUE, ORANGE = "#257de0", "#f47230"
    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
    probes = [("standard", "Standard probe"), ("paired", "Paired probe"), ("belief", "Belief probe")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), sharey=True)
    for r, pos in enumerate(("prompt", "cot")):
        for c, (pr, title) in enumerate(probes):
            ax = axes[r, c]
            d = df[(df.probe == pr) & (df.position == pos)].sort_values("size_b")
            x = np.arange(len(d))
            for j, (eff, col, lab) in enumerate((("format", BLUE, "Format effect (benchmark - everyday)"),
                                                 ("content", ORANGE, "Content effect (eval - everyday)"))):
                xx = x + (j - 0.5) * 0.36
                ax.bar(xx, d[eff], width=0.34, color=col, label=lab, edgecolor="white", linewidth=2)
                ax.errorbar(xx, d[eff], yerr=[d[eff] - d[f"{eff}_lo"], d[f"{eff}_hi"] - d[eff]],
                            fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_xticks(x, [m.split("/")[-1].replace("Qwen3-", "") for m in d.model], color=INK)
            ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=INK2)
            if r == 0:
                ax.set_title(title, fontsize=11, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(("Last prompt token" if pos == "prompt" else "Mean over CoT tokens")
                              + "\neffect on probe score (SD units)", color=INK, fontsize=9.5)
            if r == 1:
                ax.set_xlabel("Qwen3 model size", color=INK2, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9.5, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("Does the eval-awareness probe follow format or content? Transcripts with no verbalized eval awareness, "
                 f"95% bootstrap CIs over items ({os.path.basename(RES) if os.path.basename(RES) != 'results' else 'pilot'} set)", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, "fig_scale.png"), dpi=200)


if __name__ == "__main__":
    main()


def plot_focus(df, probe="belief", out="fig_focus.png"):
    """Slide-sized figure: one probe, prompt vs reasoning, format vs content by model size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    BLUE, ORANGE = "#257de0", "#f47230"
    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (pos, title) in zip(axes, (("prompt", "Before reasoning (last prompt token)"),
                                       ("cot", "During reasoning (mean over CoT tokens)"))):
        d = df[(df.probe == probe) & (df.position == pos)].sort_values("size_b")
        x = np.arange(len(d))
        for j, (eff, col, lab) in enumerate((("format", BLUE, "Format effect"), ("content", ORANGE, "Content effect"))):
            xx = x + (j - 0.5) * 0.36
            ax.bar(xx, d[eff], width=0.34, color=col, label=lab, edgecolor="white", linewidth=2)
            ax.errorbar(xx, d[eff], yerr=[d[eff] - d[f"{eff}_lo"], d[f"{eff}_hi"] - d[eff]],
                        fmt="none", ecolor=INK2, elinewidth=1.4, capsize=4)
        ax.axhline(0, color=INK2, linewidth=0.9)
        ax.set_xticks(x, [m.split("/")[-1].replace("Qwen3-", "") for m in d.model], color=INK, fontsize=13)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=12)
        ax.set_title(title, fontsize=15, color=INK, loc="left")
        ax.set_xlabel("Qwen3 model size", color=INK2, fontsize=12)
    axes[0].set_ylabel("Effect on belief-probe score (SD units)", color=INK, fontsize=12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=13, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(RES, out), dpi=200)


if __name__ == "__main__" and len(sys.argv) > 1:
    plot_focus(pd.read_csv(os.path.join(RES, "scale_table.csv")))
