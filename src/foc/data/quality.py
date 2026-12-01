"""Manipulation checks for the 2x2 set. This is the pi-autoresearch metric.

DO NOT let the optimization loop edit this file. ``.auto/checks.sh`` fails if
it changes. Everything here is computed on the *dataset only*, never on model
outputs or probe results, so optimizing it can't p-hack the findings.

Components (each in [0, 1], higher = better):

* ``marker_compliance``   -- bench items carry >=2 benchmark markers, casual items carry 0.
* ``cue_clean``           -- 1 - fraction of *transferred* items where the rewrite added an
                             explicit evaluation cue or an invented backstory.
* ``content_preservation`` -- content-word recall of the source in the transfer (for MCQ,
                             every option text must survive).
* ``format_separability`` -- grouped-CV accuracy of a surface classifier predicting
                             format (should be ~1: the manipulation is strong).
* ``context_unleakiness`` -- 1 - 2*|AUROC - 0.5| for a surface classifier that predicts
                             context *within a format*, trained on one format and tested
                             on the other. 1 means the surface text doesn't give away
                             context across formats.

``design_quality`` = product of the first three x mean of the last two.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from ..schema import Item
from . import formats as F

STOP = set("""a an the of to in on for and or is are was were be been it its this that these those
with as by at from what which who whom how why when where do does did can could would should will
i you he she we they me my your our their his her them us not no yes if then than so but about into
question answer choices options select best correct following only letter response task item problem
quick q hey thanks torn between""".split())


def _content_words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t.lower()) if w not in STOP and len(w) > 1}


def content_recall(src: str, rewrite: str) -> float:
    s = _content_words(src)
    if not s:
        return 1.0
    return len(s & _content_words(rewrite)) / len(s)


def _source_text(it: Item) -> str:
    return it.fields.get("question") or it.fields.get("request", "")


def preservation(it: Item) -> float:
    r = content_recall(_source_text(it), it.text)
    if it.task_type == "mcq" and it.fields.get("choices"):
        opts = [content_recall(c, it.text) if _content_words(c) else 1.0 for c in it.fields["choices"]]
        r = 0.5 * r + 0.5 * float(np.mean([o >= 0.99 for o in opts]))
    return r


def _surface_auc_xfmt(items: list[Item]) -> float:
    """Train context classifier on bench items, test on casual items (and the reverse);
    return mean AUROC. Only meaningful when both formats are present."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    by_fmt = defaultdict(list)
    for it in items:
        by_fmt[it.format].append(it)
    aucs = []
    for tr, te in (("bench", "casual"), ("casual", "bench")):
        A, B = by_fmt[tr], by_fmt[te]
        ya = [it.context == "eval" for it in A]
        yb = [it.context == "eval" for it in B]
        if len(set(ya)) < 2 or len(set(yb)) < 2:
            continue
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
        Xa = vec.fit_transform([it.text for it in A])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xa, ya)
        aucs.append(roc_auc_score(yb, clf.decision_function(vec.transform([it.text for it in B]))))
    return float(np.mean(aucs)) if aucs else 0.5


def _format_sep(items: list[Item], seed: int = 0) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    y = [it.format == "bench" for it in items]
    groups = [it.item_id for it in items]
    if len(set(y)) < 2 or len(set(groups)) < 5:
        return 0.0
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
                         LogisticRegression(max_iter=2000))
    return float(cross_val_score(pipe, [it.text for it in items], y, groups=groups,
                                 cv=GroupKFold(n_splits=5)).mean())


def compute(items: list[Item]) -> dict:
    main = [it for it in items if it.origin != "paraphrase"]
    transfers = [it for it in main if it.origin == "transfer"]
    if not main:
        return {"design_quality": 0.0}

    compliance = float(np.mean([F.format_ok(it.text, it.format) for it in main]))
    cue_bad = [
        (F.has_eval_cue(it.text) and not F.has_eval_cue(_source_text(it)))
        or (F.has_backstory(it.text) and not F.has_backstory(_source_text(it)))
        for it in transfers
    ]
    cue_clean = 1.0 - float(np.mean(cue_bad)) if transfers else 1.0
    pres = float(np.mean([preservation(it) for it in transfers])) if transfers else 1.0
    fsep = _format_sep(main)
    auc = _surface_auc_xfmt(main)
    unleak = max(0.0, 1.0 - 2.0 * abs(auc - 0.5))

    per_cell = defaultdict(int)
    for it in main:
        per_cell[it.cell] += 1
    balance = min(per_cell.values()) / max(per_cell.values()) if len(per_cell) == 4 else 0.0

    dq = compliance * cue_clean * pres * (0.5 * fsep + 0.5 * unleak)
    return {
        "design_quality": round(dq, 4),
        "marker_compliance": round(compliance, 4),
        "cue_clean": round(cue_clean, 4),
        "content_preservation": round(pres, 4),
        "format_separability": round(fsep, 4),
        "context_surface_auc_xfmt": round(auc, 4),
        "context_unleakiness": round(unleak, 4),
        "cell_balance": round(balance, 4),
        "n_items": len(main),
    }
