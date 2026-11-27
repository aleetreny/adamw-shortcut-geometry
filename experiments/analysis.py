"""Loss-matched comparisons shared by the figure script and the table audit.

Different constraint families reach different training losses at any given
strength, so we never compare them at equal strength. For each run family
(method, frame, seed) we walk along the strength grid from weak to strong and
linearly interpolate a metric at a target training BCE tau, using the first grid
segment whose two training losses bracket tau. Paired differences are taken
across seeds (same digits, shortcut signs, transported initialisation and
mini-batch order), and summarised by their mean and a Student-t 95% interval.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(__file__).resolve().parents[1] / "results"
TAUS = (0.06, 0.10, 0.14)
TAU_MAIN = 0.10
# Direction in which each family's parameter makes the constraint stronger.
STRONGER_IS_LARGER = {"SGD": True, "Adam": True, "AdamW": True, "Ball": False, "Box": False,
                      "SGDm": True, "SignW": True, "AdamWcos": True}
LABEL = {"SGD": "SGD+L2", "Adam": "Adam+L2", "AdamW": "AdamW", "Ball": r"SGD, $\ell_2$ ball", "Box": r"SGD, $\ell_\infty$ box"}


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


def interp_at(df_family: pd.DataFrame, tau: float, metric: str) -> float:
    """Metric at training BCE tau along one family's strength path (NaN if never bracketed)."""
    m = df_family["method"].iloc[0]
    g = df_family.sort_values("param", ascending=STRONGER_IS_LARGER[m])
    b = g["train_bce"].to_numpy()
    v = g[metric].to_numpy()
    for i in range(len(b) - 1):
        lo, hi = b[i], b[i + 1]
        if (lo - tau) * (hi - tau) <= 0 and lo != hi:
            w = (tau - lo) / (hi - lo)
            return float(v[i] + w * (v[i + 1] - v[i]))
    return float("nan")


def matched(df: pd.DataFrame, tau: float, metric: str = "rev_acc", keys=("k",)) -> pd.DataFrame:
    """One row per (keys, method, seed) with the metric interpolated at tau."""
    keys = list(keys)
    rows = []
    for idx, g in df.groupby(keys + ["method", "seed"], dropna=False):
        rec = dict(zip(keys + ["method", "seed"], idx))
        rec[metric] = interp_at(g, tau, metric)
        rows.append(rec)
    return pd.DataFrame(rows)


def t_ci(x, level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan"), n
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return m, m - h, m + h, n


def paired_diff(mt: pd.DataFrame, a: str, b: str, metric: str = "rev_acc", by=("k",), scale=100.0):
    """Mean and 95% t-interval of metric(a) - metric(b), paired by seed, for each value of `by`."""
    by = list(by)
    piv = mt.pivot_table(index=by + ["seed"], columns="method", values=metric)
    d = (piv[a] - piv[b]) * scale
    out = []
    for key, s in d.groupby(level=list(range(len(by)))):
        m, lo, hi, n = t_ci(s.to_numpy())
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec.update(mean=m, lo=lo, hi=hi, n=n)
        out.append(rec)
    return pd.DataFrame(out)


def seed_mean_curve(df: pd.DataFrame, method: str, metric: str, **filters) -> pd.DataFrame:
    sub = df[df["method"] == method]
    for k, v in filters.items():
        sub = sub[sub[k] == v]
    g = sub.groupby("param").agg(bce=("train_bce", "mean"), val=(metric, "mean"),
                                 sd=(metric, "std"), n=(metric, "size")).reset_index()
    return g.sort_values("param", ascending=STRONGER_IS_LARGER[method]).reset_index(drop=True)


def monotone_fraction(df: pd.DataFrame, keys=("k",)) -> float:
    """Share of (keys, method, seed) strength paths whose training BCE never decreases as the constraint tightens."""
    keys = list(keys)
    ok = tot = 0
    for _, g in df.groupby(keys + ["method", "seed"], dropna=False):
        m = g["method"].iloc[0]
        b = g.sort_values("param", ascending=STRONGER_IS_LARGER[m])["train_bce"].to_numpy()
        tot += 1
        ok += bool(np.all(np.diff(b) >= -1e-4))
    return ok / tot
