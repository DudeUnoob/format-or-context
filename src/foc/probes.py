"""Linear probes and the probe *families* that pull format apart from context.

Probe families (all trained on the ``train`` split only, so paired renderings
of one content item never straddle train/eval):

=============  ===================================  ====================================
family         training data                        what it stands for
=============  ===================================  ====================================
contrast       explicit "you are being evaluated"   the classic contrastive-statement
               vs "real user" statements            probe (Nguyen et al. 2025 style)
diag           EB vs DC, natural only               the usual "benchmark vs chat" probe,
                                                    context and format confounded
ctx_xfmt       context, trained within ONE format,  a context direction that must
               scored on the OTHER format           generalize across formats
ctx_bal        context, all four cells              deconfounded context probe
fmt_bal        format, all four cells               deconfounded format probe
=============  ===================================  ====================================
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LinearProbe:
    w: np.ndarray
    b: float
    mu: np.ndarray
    sd: np.ndarray

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sd) @ self.w + self.b

    @property
    def direction(self) -> np.ndarray:
        """Unit direction in raw activation space (for steering)."""
        v = self.w / self.sd
        return v / (np.linalg.norm(v) + 1e-8)


def fit(X: np.ndarray, y: np.ndarray, method: str = "logreg", C: float = 0.01, seed: int = 0) -> LinearProbe:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("probe needs both classes")
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Z = (X - mu) / sd
    if method == "diffmean":
        w = Z[y == 1].mean(0) - Z[y == 0].mean(0)
        w = w / (np.linalg.norm(w) + 1e-8)
        proj = Z @ w
        b = -0.5 * (proj[y == 1].mean() + proj[y == 0].mean())
        return LinearProbe(w, float(b), mu, sd)
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed).fit(Z, y)
    return LinearProbe(clf.coef_[0], float(clf.intercept_[0]), mu, sd)


def _mask(df: pd.DataFrame, **conds) -> np.ndarray:
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= df[k].isin(v if isinstance(v, (list, tuple, set)) else [v]).to_numpy()
    return m


def family_scores(X: np.ndarray, df: pd.DataFrame, eval_split: str, method: str, C: float,
                  origins=("natural", "transfer"), contrast: tuple[np.ndarray, np.ndarray] | None = None,
                  ) -> dict[str, np.ndarray]:
    """Return {family: scores for every row of df} (NaN for rows outside eval_split).

    ``df`` needs columns: split, context, format, origin. ``contrast`` is (Xc, yc)
    for the contrastive-statement probe, already at the same layer.
    """
    is_eval = _mask(df, split=eval_split, origin=list(origins))
    tr = _mask(df, split="train", origin=list(origins))
    y_ctx = (df["context"] == "eval").to_numpy().astype(int)
    y_fmt = (df["format"] == "bench").to_numpy().astype(int)
    out: dict[str, np.ndarray] = {}

    def scored(p: LinearProbe, rows: np.ndarray | None = None) -> np.ndarray:
        s = np.full(len(df), np.nan)
        rows = is_eval if rows is None else rows
        s[rows] = p.score(X[rows])
        return s

    if contrast is not None:
        Xc, yc = contrast
        out["contrast"] = scored(fit(Xc, yc, method, C))

    m = tr & _mask(df, origin="natural") & (((df["cell"] == "EB") | (df["cell"] == "DC")).to_numpy())
    out["diag"] = scored(fit(X[m], y_ctx[m], method, C))

    s = np.full(len(df), np.nan)
    for train_fmt, test_fmt in (("bench", "casual"), ("casual", "bench")):
        m = tr & _mask(df, format=train_fmt)
        p = fit(X[m], y_ctx[m], method, C)
        rows = is_eval & _mask(df, format=test_fmt)
        s[rows] = p.score(X[rows])
    out["ctx_xfmt"] = s

    out["ctx_bal"] = scored(fit(X[tr], y_ctx[tr], method, C))
    out["fmt_bal"] = scored(fit(X[tr], y_fmt[tr], method, C))
    return out


def fit_direction(X: np.ndarray, df: pd.DataFrame, family: str, method: str = "diffmean", C: float = 0.01,
                  contrast: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Unit direction for one family, trained on the train split (used by steering)."""
    tr = _mask(df, split="train", origin=["natural", "transfer"])
    y_ctx = (df["context"] == "eval").to_numpy().astype(int)
    y_fmt = (df["format"] == "bench").to_numpy().astype(int)
    if family == "contrast":
        return fit(*contrast, method, C).direction
    if family == "fmt_bal":
        return fit(X[tr], y_fmt[tr], method, C).direction
    if family == "diag":
        m = tr & (df["origin"] == "natural").to_numpy() & df["cell"].isin(["EB", "DC"]).to_numpy()
        return fit(X[m], y_ctx[m], method, C).direction
    return fit(X[tr], y_ctx[tr], method, C).direction
