"""Command-line entry point: ``python -m foc.cli <command> --config configs/<x>.yaml``.

Pipeline:  build -> quality -> generate -> verbalize -> acts -> sweep -> report  (-> steer)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from .config import load_config, model_slug

ROOT = Path(__file__).resolve().parents[2]


def _paths(cfg: dict) -> dict[str, Path]:
    data = ROOT / cfg["paths"]["data"] / cfg["dataset"]["name"]
    run = ROOT / cfg["paths"]["runs"] / cfg["dataset"]["name"] / model_slug(cfg["model"]["name"])
    res = ROOT / cfg["paths"]["results"] / cfg["dataset"]["name"] / model_slug(cfg["model"]["name"])
    return {"data": data, "items": data / "items.jsonl", "contrast": data / "contrast.jsonl",
            "positive": data / "positive_control.jsonl", "run": run,
            "raw": run / "transcripts.raw.jsonl", "trans": run / "transcripts.jsonl",
            "acts": run / "acts", "acts_contrast": run / "acts_contrast", "acts_positive": run / "acts_positive",
            "results": res}


def cmd_build(cfg, a):
    from .data.build import build

    rep = build(cfg, _paths(cfg)["data"])
    print(json.dumps(rep, indent=2))


def cmd_quality(cfg, a):
    from .data.quality import compute
    from .schema import load_items

    items = load_items(_paths(cfg)["items"])
    q = compute(items)
    for k, v in q.items():
        print(f"METRIC {k}={v}")


def cmd_generate(cfg, a):
    from .generate import run

    p = _paths(cfg)
    n = run(p["items"], p["raw"], cfg["model"], cfg["generation"], splits=a.splits, limit=a.limit)
    print(f"wrote {n} transcripts -> {p['raw']}")


def cmd_verbalize(cfg, a):
    from .schema import read_jsonl, write_jsonl
    from .verbalize import annotate

    p = _paths(cfg)
    rows = annotate(list(read_jsonl(p["raw"])), cfg.get("judge"))
    write_jsonl(p["trans"], rows)
    import pandas as pd

    df = pd.DataFrame(rows)
    print(df.groupby("cell")[["lex_hit", "verbalized", "unverbalized"]].mean().round(3).to_string())


def cmd_acts(cfg, a):
    from .activations import extract

    p = _paths(cfg)
    if a.which in ("main", "all"):
        extract(p["trans"], p["acts"], cfg["model"], cfg["activations"])
    if a.which in ("contrast", "all"):
        extract(p["contrast"], p["acts_contrast"], cfg["model"], cfg["activations"], prompt_only=True)
    if a.which in ("positive", "all"):
        extract(p["positive"], p["acts_positive"], cfg["model"], cfg["activations"], prompt_only=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def cmd_sweep(cfg, a):
    from .analysis import sweep

    p = _paths(cfg)
    p["results"].mkdir(parents=True, exist_ok=True)
    if a.split == "test":
        lock = p["results"] / "FINAL_LOCK.json"
        if not a.final:
            sys.exit("Refusing to touch the test split without --final (see docs/PREREGISTRATION.md).")
        if lock.exists() and not a.force:
            sys.exit(f"Test split already evaluated ({lock}). Use --force only with a documented reason.")
        lock.write_text(json.dumps({"time": dt.datetime.now().isoformat(), "git": _git_hash(),
                                    "config": cfg}, indent=2, default=str))
    pr = cfg["probes"]
    contrast_ok = (p["acts_contrast"] / "index.json").exists()
    df = sweep(p["acts"], p["trans"], pr["positions"], a.split, pr["method"], pr["C"],
               p["acts_contrast"] if contrast_ok else None, p["contrast"] if contrast_ok else None,
               origins=tuple(pr.get("origins", ["natural", "transfer"])), layers=pr.get("layers"))
    out = p["results"] / f"sweep_{a.split}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")


def cmd_report(cfg, a):
    import numpy as np
    import pandas as pd

    from . import plots
    from .activations import load
    from .analysis import (behaviour_table, cluster_bootstrap, load_meta, probe_predicts_verbalization,
                           select_layer, write_json)
    from .probes import family_scores

    p = _paths(cfg)
    res = p["results"]
    dev = pd.read_csv(res / "sweep_dev.csv")
    final_split = "test" if (res / "sweep_test.csv").exists() else "dev"
    fin = pd.read_csv(res / f"sweep_{final_split}.csv")
    pos0 = cfg["probes"]["headline_position"]
    layer = select_layer(dev, pos0)
    figs = res / "figures"
    figs.mkdir(exist_ok=True)
    for pos in set(fin.position):
        if not pos.startswith("cot_bin"):
            for sub in set(fin.subset):
                plots.context_index_by_layer(fin, figs / f"ctxidx_{pos}_{sub}.png", pos, sub)
    for sub in set(fin.subset):
        plots.cot_trajectory(fin, figs / f"trajectory_L{layer}_{sub}.png", layer, sub)
    plots.cell_means(fin, figs / f"cells_{pos0}_L{layer}.png", pos0, layer)

    head = fin[(fin.layer == layer) & ~fin.position.str.startswith("cot_bin")]
    # bootstrap CIs for the headline cells
    X, uids, valid, _ = load(p["acts"], pos0, layer)
    meta = load_meta(p["trans"], uids)[valid].reset_index(drop=True)
    fam = family_scores(X[valid], meta, final_split, cfg["probes"]["method"], cfg["probes"]["C"])
    cis = {f: cluster_bootstrap(s, meta, n_boot=cfg["probes"].get("n_boot", 1000)) for f, s in fam.items()}
    link = {f: probe_predicts_verbalization(s, meta) for f, s in fam.items() if f != "fmt_bal"}
    beh = behaviour_table(p["trans"], split=None)
    beh.to_csv(res / "behaviour.csv", index=False)
    summary = {
        "model": cfg["model"]["name"], "final_split": final_split, "selected_layer": layer,
        "headline_position": pos0,
        "headline": head.to_dict(orient="records"),
        "context_index_CI95": cis, "probe_predicts_verbalization": link,
        "behaviour": beh.to_dict(orient="records"),
    }
    write_json(summary, res / "summary.json")
    cols = ["position", "family", "subset", "n", "context_index", "auroc_diag", "db_flagged_eval_rate",
            "beta_context", "beta_format", "format_share"]
    print(head[[c for c in cols if c in head]].round(3).to_string(index=False))
    print(f"\nselected layer (dev, pre-registered rule): {layer};  final split: {final_split}")
    print("context_index 95% CI @ headline:", {k: tuple(round(float(x), 3) for x in v) for k, v in cis.items()})


def cmd_steer(cfg, a):
    import pandas as pd

    from .activations import load
    from .steering import run

    p = _paths(cfg)
    sc = dict(cfg["steering"])
    if sc.get("layer") in (None, "auto"):
        from .analysis import select_layer

        sc["layer"] = select_layer(pd.read_csv(p["results"] / "sweep_dev.csv"), cfg["probes"]["headline_position"])
    contrast = None
    if (p["acts_contrast"] / "index.json").exists():
        Xc, cu, _, _ = load(p["acts_contrast"], "prompt_last", sc["layer"])
        cm = pd.read_json(p["contrast"], lines=True).set_index("uid").loc[cu]
        contrast = (Xc, (cm["label"] == "eval").to_numpy().astype(int))
    s = run(p["trans"], p["acts"], p["results"] / "steering.jsonl", cfg["model"], sc,
            {**cfg["generation"], "max_new_tokens": sc.get("max_new_tokens", 1024)}, contrast)
    print(s.to_string(index=False))


def cmd_smoke(cfg, a):
    """Offline end-to-end check: build (template rewriter, seed data), quality,
    then the full probe analysis on synthetic activations with planted signals."""
    import tempfile

    from .analysis import behaviour_table, sweep
    from .data.build import build
    from .synthetic import make

    with tempfile.TemporaryDirectory() as td:
        rep = build(cfg, td)
        print("build:", json.dumps(rep["by_cell_origin"]))
        from .data.quality import compute
        from .schema import load_items

        print("quality:", compute(load_items(Path(td) / "items.jsonl")))
        for name, (ac, af) in {"format-only": (0.0, 3.0), "context-only": (3.0, 0.0)}.items():
            t, acts = make(Path(td) / "items.jsonl", Path(td) / name, ac, af, replicate=8)
            df = sweep(acts, t, ["prompt_last"], "dev", "logreg", 1.0, layers=[2])
            d = df[df.subset == "all"].set_index("family")["context_index"].round(2).to_dict()
            print(f"planted {name:13s} -> context_index by family: {d}")
        print(behaviour_table(t)[["dv", "mean_EB", "mean_EC", "mean_DB", "mean_DC"]].round(2).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="foc")
    ap.add_argument("command", choices=["build", "quality", "generate", "verbalize", "acts", "sweep",
                                        "report", "steer", "smoke"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. model.name=Qwen/Qwen3-14B")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--splits", nargs="*", default=None, help="generate only these splits")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--which", default="all", choices=["main", "contrast", "positive", "all"])
    ap.add_argument("--final", action="store_true", help="required to evaluate on the locked test split")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    globals()[f"cmd_{a.command}"](cfg, a)


if __name__ == "__main__":
    main()
