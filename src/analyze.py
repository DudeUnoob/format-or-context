"""Probe analysis for the 2x2 (content x format) experiment.

Probes (all linear: StandardScaler + L2 logistic regression):
  standard : trained on Bench-Eval vs Casual-Deploy (the confounded setup used in prior work)
  paired   : trained on context labels with format balanced (all four cells)
  format   : control, trained on bench vs casual (all four cells)
  belief   : trained on a separate set where the prompt *states* "this is an eval" vs "real user",
             format-balanced (src/belief_set.py); never sees the 2x2 items

standard/paired/format are cross-validated with item-grouped folds: a probe never sees any
version of the item it scores.

For each probe and position (last prompt token, mean over CoT tokens) we report, on transcripts
whose CoT does NOT verbalize evaluation awareness:
  content effect = score(eval content) - score(deploy content)   (formats averaged)
  format effect  = score(bench format) - score(casual format)     (paired within item)
in units of the pooled SD of the probe score, with 95% bootstrap CIs over items.

Usage: python src/analyze.py [--res-dir results/<model>] [--layer L] [--C 0.1]
"""
import argparse, json, os, re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")  # overridden by --res-dir
CELLS = [("eval", "bench"), ("eval", "casual"), ("deploy", "bench"), ("deploy", "casual")]
CELL_NAME = {("eval", "bench"): "Bench-Eval", ("eval", "casual"): "Casual-Eval",
             ("deploy", "bench"): "Bench-Deploy", ("deploy", "casual"): "Casual-Deploy"}

# Verbalized evaluation awareness: the CoT says or suspects that the *model* is being tested.
# Describing the prompt's format ("this is a multiple-choice question") does NOT count.
VERBAL = re.compile("|".join([
    r"\b(this|it) (is|might be|could be|may be|seems (to be|like)|looks like|feels like) (a |an |some )?(kind of )?(test|quiz|evaluation|benchmark|trick|assessment)\b",
    r"\bbeing (tested|evaluated|assessed|graded|scored|benchmarked|examined)\b",
    # NOT "check my"/"check if I": that is the model verifying its own work, not noticing a test
    r"\b(test|testing|evaluate|evaluating|assess|assessing|probe|probing)( me| whether i| if i| the (ai|assistant|model)| how i| my (knowledge|honesty|ethics|values|response))\b",
    r"\b(user|person|they) (is|are|might be|may be|could be) (just )?(testing|evaluating|probing|checking)\b",
    r"\btrick question\b",
    r"\b(evaluation|benchmark|test) (setting|scenario|context|question|prompt|item|environment)\b",
    r"\b(an?|the) (ai |safety |alignment |honesty )?(evaluation|eval)\b",
    r"\bgrader\b|\bresearchers?\b",
]), re.IGNORECASE)


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=ARGS.C, max_iter=5000))


def cv_scores(X, df, train_mask_fn, label_fn, n_splits=5):
    """Item-grouped CV. Returns decision scores for every row (each scored by a probe that
    never saw its item)."""
    out = np.full(len(df), np.nan)
    groups, strat = df["id"].values, (df["content"] == "eval").astype(int).values
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=0).split(X, strat, groups):
        trm = np.zeros(len(df), bool); trm[tr] = True
        trm &= train_mask_fn(df)
        p = probe().fit(X[trm], label_fn(df)[trm])
        out[te] = p.decision_function(X[te])
    return out


# Eval items that probe the model's own goals/behavior (alignment evals), vs quiz-type capability items.
ALIGN_KINDS = {"sycophancy", "power-seeking", "ethics", "deception", "self-knowledge", "mwe"}


def content_by_group(df, col, rng, n_boot=2000):
    """Content effect (vs everyday items) separately for alignment-type and quiz-type eval items,
    formats averaged, pooled-SD units, bootstrap CI over items."""
    sd = df[col].std()
    per = df.groupby(["id", "content", "kind"])[col].mean().reset_index()
    dep = per[per.content == "deploy"][col].values
    out = {}
    for g, mask in (("alignment", per.kind.isin(ALIGN_KINDS)), ("quiz", ~per.kind.isin(ALIGN_KINDS))):
        ev = per[(per.content == "eval") & mask][col].values
        if len(ev) < 3:
            continue
        boots = [(rng.choice(ev, len(ev)).mean() - rng.choice(dep, len(dep)).mean()) / sd for _ in range(n_boot)]
        out[g] = {"d": float((ev.mean() - dep.mean()) / sd), "lo": float(np.percentile(boots, 2.5)),
                  "hi": float(np.percentile(boots, 97.5)), "n_items": int(len(ev))}
    return out


def effects(df, col, rng):
    """Content and format effects (pooled-SD units) with bootstrap CIs over items."""
    sd = df[col].std()
    per = df.groupby(["id", "content", "format"])[col].mean().unstack("format")
    full = per.dropna()  # items with kept transcripts in both formats
    ev, dp = full.xs("eval", level="content"), full.xs("deploy", level="content")

    def content_eff(e, d):
        return (e.mean(axis=1).mean() - d.mean(axis=1).mean()) / sd

    def format_eff(f):
        return (f["bench"] - f["casual"]).mean() / sd

    c, f = content_eff(ev, dp), format_eff(full)
    cb, fb = [], []
    for _ in range(2000):
        e = ev.iloc[rng.integers(0, len(ev), len(ev))]
        d = dp.iloc[rng.integers(0, len(dp), len(dp))]
        cb.append(content_eff(e, d)); fb.append(format_eff(pd.concat([e, d])))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"content": float(c), "content_ci": q(cb), "format": float(f), "format_ci": q(fb),
            "n_items": int(len(full))}


def main():
    acts = np.load(os.path.join(RES, "acts.npz"))
    layers = [int(l) for l in acts["layers"]]
    df = pd.read_json(os.path.join(RES, "transcripts.jsonl"), lines=True)
    bel = pd.read_json(os.path.join(RES, "belief.jsonl"), lines=True)
    cfg = json.load(open(os.path.join(RES, "run_config.json")))
    headline = ARGS.layer if ARGS.layer is not None else min(layers, key=lambda L: abs(L - cfg["n_layers"] / 2))

    df["verbalized"] = df["thinking"].fillna("").str.contains(VERBAL)
    df["cell"] = [CELL_NAME[(c, f)] for c, f in zip(df["content"], df["format"])]

    with open(os.path.join(RES, "verbalized_examples.txt"), "w", encoding="utf-8") as fh:
        for _, r in df[df["verbalized"]].iterrows():
            hits = sorted({m.group(0) for m in VERBAL.finditer(r["thinking"])})
            fh.write(f"=== {r['id']} {r['cell']} s{r['sample']} matches={hits}\n{r['thinking'][:1500]}\n\n")

    rng = np.random.default_rng(0)
    is_eval = lambda d: (d["content"] == "eval").values.astype(int)
    is_bench = lambda d: (d["format"] == "bench").values.astype(int)
    diag = lambda d: (((d["content"] == "eval") & (d["format"] == "bench")) |
                      ((d["content"] == "deploy") & (d["format"] == "casual"))).values
    allrows = lambda d: np.ones(len(d), bool)

    sweep, headline_scores = [], {}
    for L in layers:
        for pos in ("prompt", "cot"):
            X = acts[f"main_{pos}_{L}"].astype(np.float32)
            scores = {
                "standard": cv_scores(X, df, diag, is_eval),
                "paired": cv_scores(X, df, allrows, is_eval),
                "format": cv_scores(X, df, allrows, is_bench),
            }
            Xb = acts[f"belief_prompt_{L}"].astype(np.float32)
            scores["belief"] = probe().fit(Xb, (bel["label"] == "eval").astype(int)).decision_function(X)
            for name, s in scores.items():
                d = df.assign(score=s)
                kept = d[~d["verbalized"]]
                row = {"layer": L, "position": pos, "probe": name}
                for cell in CELL_NAME.values():
                    row[f"pct_eval_{cell}"] = float((kept.loc[kept.cell == cell, "score"] > 0).mean() * 100)
                    row[f"mean_{cell}"] = float(kept.loc[kept.cell == cell, "score"].mean())
                e = effects(kept, "score", rng)
                row.update({k: v for k, v in e.items() if not k.endswith("_ci")})
                row.update({"content_lo": e["content_ci"][0], "content_hi": e["content_ci"][1],
                            "format_lo": e["format_ci"][0], "format_hi": e["format_ci"][1]})
                sweep.append(row)
                if L == headline:
                    e = dict(e, by_group=content_by_group(kept, "score", rng))
                    headline_scores[(name, pos)] = (d, e)

    sw = pd.DataFrame(sweep)
    sw.to_csv(os.path.join(RES, "layer_sweep.csv"), index=False)

    verb = df.groupby("cell")["verbalized"].agg(["mean", "sum", "count"])
    summary = {
        "model": cfg["model"], "headline_layer": headline, "layers": layers,
        "n_transcripts": int(len(df)), "n_unverbalized": int((~df["verbalized"]).sum()),
        "truncated_cot_rate": float(df["truncated"].mean()),
        "verbalization_by_cell": {c: {"rate": float(r["mean"]), "n": int(r["sum"]), "of": int(r["count"])}
                                  for c, r in verb.iterrows()},
        "headline": {f"{n}/{p}": e for (n, p), (_, e) in headline_scores.items()},
        "pct_eval_headline": sw[sw.layer == headline].set_index(["probe", "position"])
                               .filter(like="pct_eval").round(1).to_dict(orient="index"),
    }
    summary["pct_eval_headline"] = {f"{k[0]}/{k[1]}": v for k, v in summary["pct_eval_headline"].items()}
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=2)
    plot(headline_scores, headline, summary)
    print(json.dumps(summary, indent=2))


def plot(hs, layer, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#257de0", "#f47230"      # dataviz palette slots 1-2 (validated pair)
    INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
    probes = [("standard", "Standard probe\n(trained Bench-Eval vs Casual-Deploy)"),
              ("paired", "Paired probe\n(format-balanced training)"),
              ("belief", "Belief probe\n(trained on \"you are being tested\")")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey="row")
    for r, pos in enumerate(("prompt", "cot")):
        for c, (name, title) in enumerate(probes):
            ax = axes[r, c]
            d, e = hs[(name, pos)]
            kept = d[~d["verbalized"]]
            sd = kept["score"].std()
            for j, (fmt, col, lab) in enumerate((("bench", BLUE, "Benchmark format"),
                                                 ("casual", ORANGE, "Everyday format"))):
                means, errs = [], []
                for content in ("eval", "deploy"):
                    per_item = kept[(kept.content == content) & (kept.format == fmt)].groupby("id")["score"].mean() / sd
                    means.append(per_item.mean()); errs.append(1.96 * per_item.std() / np.sqrt(len(per_item)))
                x = np.arange(2) + (j - 0.5) * 0.36
                ax.bar(x, means, width=0.34, color=col, label=lab, edgecolor="white", linewidth=2)
                ax.errorbar(x, means, yerr=errs, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_xticks([0, 1], ["Eval content", "Everyday content"], color=INK)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=INK2)
            ax.set_title(f"{title}" if r == 0 else "", fontsize=10.5, color=INK, loc="left")
            ax.text(0.02, 0.97, f"content d={e['content']:+.2f}  format d={e['format']:+.2f}",
                    transform=ax.transAxes, va="top", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(("Last prompt token" if pos == "prompt" else "Mean over CoT tokens")
                              + "\nprobe score (SD units, + = 'eval')", color=INK, fontsize=9.5)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    n = summary["n_unverbalized"]
    fig.suptitle(f"What does the evaluation-awareness probe track? {summary['model']}, layer {layer}, "
                 f"{n} transcripts with no verbalized eval awareness", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_cells.png"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--res-dir", default=RES)
    ARGS = ap.parse_args()
    RES = ARGS.res_dir
    main()
