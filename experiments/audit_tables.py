"""Regenerate every table and check the numbers quoted in the paper from results/*.csv, without retraining.

    python experiments/audit_tables.py                 # verify (exit code 1 on any mismatch)
    python experiments/audit_tables.py --write-tables  # regenerate paper/tables/*.tex from the CSVs, then verify

Checks
  1. Each LaTeX table in paper/tables/ is byte-identical to the one regenerated from the CSVs.
  2. Each number quoted in the abstract, body and appendix (claims() below) is recomputed from the
     CSVs at the printed precision, with its sign, and must appear in the file where it is quoted.
     Figures are regenerated separately by make_figures.py and are not compared here.
  3. Bookkeeping: run counts, monotone loss paths, no missing interpolations where they are used,
     and the transport identity for SGD+L2 and the Frobenius ball.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"
SECTIONS = ROOT / "paper" / "sections"
TAU = A.TAU_MAIN


# ---------------------------------------------------------------------------
# Data and derived quantities
# ---------------------------------------------------------------------------
def load_all():
    d = {n: A.load(n) for n in ("e1_support_sweep", "e2_rotations", "e3_negative_control", "e4_trainable_head",
                                "e5_sensitivity", "e6_vasudeva_replication", "e7_transport_identity", "core_geometry")}
    return d


def pm(m, lo, hi, nd=1):
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def fmt_ci(m, lo, hi, nd=1):
    """Table cell: mean with 95% interval."""
    return f"${m:+.{nd}f}$ {{\\scriptsize[${lo:+.{nd}f}$, ${hi:+.{nd}f}$]}}"


def contrast(mt, a, b, by, **sel):
    d = A.paired_diff(mt, a, b, by=by)
    for k, v in sel.items():
        d = d[d[k] == v]
    assert len(d) == 1, (a, b, sel, len(d))
    r = d.iloc[0]
    return float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"])


def ball_reference_for_e2(e1, e2):
    """Ball runs from E1 at k = 4 re-labelled into every E2 frame (valid by the transport identity)."""
    ball = e1[(e1["k"] == 4) & (e1["method"] == "Ball")]
    out = []
    for (kind, q), _ in e2.groupby(["frame", "frame_arg"]):
        b = ball.copy()
        b["frame"], b["frame_arg"] = kind, q
        out.append(b)
    return pd.concat([e2] + out, ignore_index=True)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
ORDER = ["SGD", "Adam", "Ball", "AdamW", "Box"]
TEX_NAME = {"SGD": "SGD+L2", "Adam": "Adam+L2", "Ball": r"SGD, $\ell_2$ ball", "AdamW": "AdamW",
            "Box": r"SGD, $\ell_\infty$ box"}


def table_main(e1):
    """Table 1: loss-matched comparison at tau = 0.10, k = 4 versus k = 196."""
    cols = [("rev_acc", 100, 1), ("neut_acc", 100, 1), ("dfr_rev_acc", 100, 1), ("sc_align_mean_abs", 1, 3)]
    vals = {}
    for met, sc, nd in cols:
        mt = A.matched(e1[e1["k"].isin([4, 196])], TAU, metric=met)
        g = mt.groupby(["k", "method"])[met].mean() * sc
        for (k, m), v in g.items():
            vals[(met, k, m)] = f"{v:.{nd}f}"
    lines = []
    for m in ORDER:
        row = [TEX_NAME[m]]
        for met, _, _ in cols:
            row += [vals[(met, 4, m)], vals[(met, 196, m)]]
        lines.append(" & ".join(row) + r" \\")
    mt = A.matched(e1[e1["k"].isin([4, 196])], TAU)
    lines.append(r"\midrule")
    for a, b, lab in (("AdamW", "SGD", r"AdamW $-$ SGD+L2"), ("Box", "Ball", r"box $-$ ball")):
        c4 = contrast(mt, a, b, ("k",), k=4)
        c196 = contrast(mt, a, b, ("k",), k=196)
        lines.append(f"{lab} & \\multicolumn{{8}}{{l}}{{{fmt_ci(*c4[:3])} at $k=4$; \\quad {fmt_ci(*c196[:3])} at $k=196$}} \\\\")
    return "\n".join(lines) + "\n"


def _sweep_rows(e1):
    rows = {}
    for tau in A.TAUS:
        mt = A.matched(e1, tau)
        for a, b in (("AdamW", "SGD"), ("Box", "Ball"), ("Adam", "SGD")):
            d = A.paired_diff(mt, a, b, by=("k",))
            for _, r in d.iterrows():
                rows[(int(r["k"]), a, tau)] = (r["mean"], r["lo"], r["hi"])
    return rows


def table_sweep(e1, families=("AdamW", "Box")):
    """Appendix tables: paired gaps against support k at three loss levels."""
    rows = _sweep_rows(e1)
    lines = []
    for k in sorted({k for k, _, _ in rows}):
        cells = [str(k)]
        for a in families:
            for tau in A.TAUS:
                m, lo, hi = rows[(k, a, tau)]
                cells.append(f"${m:+.1f}\\pm{(hi - lo) / 2:.1f}$")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def table_rotations(e1, e2, geom):
    """Appendix table: random orthogonal maps, per draw, at tau = 0.10."""
    e2b = ball_reference_for_e2(e1, e2)
    mt = A.matched(e2b, TAU, keys=("frame", "frame_arg"))
    g = geom.set_index("direction")["l1_over_l2"]
    lines = []
    names = {"core": "digit block", "shortcut": "shortcut block", "full": "whole input"}
    for kind in ("core", "shortcut", "full"):
        for q in sorted(e2["frame_arg"].unique()):
            aw = contrast(mt, "AdamW", "SGD", ("frame", "frame_arg"), frame=kind, frame_arg=q)
            bx = contrast(mt, "Box", "Ball", ("frame", "frame_arg"), frame=kind, frame_arg=q)
            if kind == "core":
                ku, kc = 2.0, g[f"core_mean_difference_core_rotation_{q}"]
            elif kind == "shortcut":
                ku, kc = g[f"shortcut_shortcut_rotation_{q}"], g["core_mean_difference_pixel_basis"]
            else:
                ku, kc = g[f"shortcut_full_rotation_{q}"], g[f"core_mean_difference_full_rotation_{q}"]
            lab = names[kind] if q == 1 else ""
            lines.append(f"{lab} & {int(q)} & {ku:.2f} & {kc:.2f} & {fmt_ci(*aw[:3])} & {fmt_ci(*bx[:3])} \\\\")
        if kind != "full":
            lines.append(r"\addlinespace")
    return "\n".join(lines) + "\n"


def _pmh(c3):
    m, lo, hi = c3[:3]
    return f"${m:+.1f}\\pm{(hi - lo) / 2:.1f}$"


def table_head(d):
    """Appendix table: second layer and biases trained, ten seeds."""
    e4 = d["e4_trainable_head"]
    lines = []
    for tau in (0.06, 0.10):
        mt = A.matched(e4, tau)
        cells = [f"{tau:.2f}"]
        for a in ("AdamW", "Adam"):
            for k in (4, 196):
                cells.append(_pmh(contrast(mt, a, "SGD", ("k",), k=k)))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def table_controls(d):
    """Appendix table: step size and horizon, five seeds, matched BCE 0.10."""
    e5 = d["e5_sensitivity"]
    mt = A.matched(e5, TAU, keys=("steps", "lr_mult", "k"))
    lines = []
    for steps, lrm, lab in ((1500, 0.5, r"step sizes $\times 0.5$"), (1500, 2.0, r"step sizes $\times 2$"),
                            (3000, 1.0, r"3{,}000 steps")):
        cells = [lab]
        for a in ("AdamW", "Box"):
            for k in (4, 196):
                cells.append(_pmh(contrast(mt, a, "SGD", ("steps", "lr_mult", "k"), steps=steps, lr_mult=lrm, k=k)))
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def table_negative(e3):
    g = e3.groupby(["k", "method"]).agg(bce_lo=("train_bce", "min"), bce_hi=("train_bce", "max"),
                                        rev_min=("rev_acc", "min"), neut_min=("neut_acc", "min"),
                                        flip_max=("flip_rate", "max")).reset_index()
    seedmean = e3.groupby(["k", "method", "param"])[["rev_acc", "neut_acc", "flip_rate"]].mean().reset_index()
    lines = []
    for m in ORDER:
        cells = [TEX_NAME[m]]
        for k in (4, 196):
            s = seedmean[(seedmean["k"] == k) & (seedmean["method"] == m)]
            cells += [f"{100 * s['rev_acc'].min():.1f}--{100 * s['rev_acc'].max():.1f}",
                      f"{100 * s['neut_acc'].min():.1f}--{100 * s['neut_acc'].max():.1f}",
                      f"{100 * s['flip_rate'].max():.1f}"]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def build_tables(d):
    return {
        "tab_main.tex": table_main(d["e1_support_sweep"]),
        "tab_sweep.tex": table_sweep(d["e1_support_sweep"]),
        "tab_sweep_adam.tex": table_sweep(d["e1_support_sweep"], families=("Adam",)),
        "tab_rotations.tex": table_rotations(d["e1_support_sweep"], d["e2_rotations"], d["core_geometry"]),
        "tab_head.tex": table_head(d),
        "tab_controls.tex": table_controls(d),
        "tab_negative.tex": table_negative(d["e3_negative_control"]),
    }


# ---------------------------------------------------------------------------
# Numbers quoted in the running text
# ---------------------------------------------------------------------------
def _bracket_width(g, tau):
    m = g["method"].iloc[0]
    b = g.sort_values("param", ascending=A.STRONGER_IS_LARGER[m])["train_bce"].to_numpy()
    for i in range(len(b) - 1):
        if (b[i] - tau) * (b[i + 1] - tau) <= 0 and b[i] != b[i + 1]:
            return b[i + 1] - b[i]
    return float("nan")


def claims(d):
    """(file, claim id, exact string as it appears in that file's flattened text), recomputed from the CSVs.

    Signs are part of the strings, so a number quoted with the wrong direction fails.
    """
    import json
    e1, e2, e3 = d["e1_support_sweep"], d["e2_rotations"], d["e3_negative_control"]
    e4, e5, e6, e7 = d["e4_trainable_head"], d["e5_sensitivity"], d["e6_vasudeva_replication"], d["e7_transport_identity"]
    g = d["core_geometry"].set_index("direction")["l1_over_l2"]
    C = []

    def c(where, name, val):
        C.append((where, name, val))

    def sci(x):
        m, e = f"{x:.1e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"

    def ci(t, nd=1):
        return f"[{t[1]:+.{nd}f}, {t[2]:+.{nd}f}]"

    mt = A.matched(e1, TAU)
    gap = {(a, k): contrast(mt, a, b, ("k",), k=k) for a, b in (("AdamW", "SGD"), ("Box", "Ball"), ("Adam", "SGD"))
           for k in (4, 196)}

    # ---- abstract and introduction
    assert gap[("AdamW", 4)][0] > 0 > gap[("AdamW", 196)][0]
    c("abstract", "headline", f"AdamW is {gap[('AdamW', 4)][0]:.1f} percentage points more accurate than SGD+L2 when the "
      f"four-coordinate shortcut is reversed at test time, and {-gap[('AdamW', 196)][0]:.1f} points less accurate")
    c("body", "headline", f"beats SGD+L2 by {gap[('AdamW', 4)][0]:.1f} percentage points (pp) when the shortcut sits on four "
      f"coordinates and loses to it by {-gap[('AdamW', 196)][0]:.1f} pp")
    inv = e7[e7["method"].isin(["SGD", "Ball"])]
    assert int(e7[e7["method"] == "SGD"]["n_pred_diff"].sum()) == 0
    c("body", "intro_no_change", "SGD+L2 does not change a single one of its 3,920 test predictions")
    # ---- section 2
    rho = e1[e1["rho"] == 0.95]
    lowest = bool((rho["rev_acc"] <= rho[["same_acc", "neut_acc"]].min(axis=1)).all())
    c("body", "reversed_lowest", "the lowest of the three in every run with a predictive shortcut" if lowest else "not lowest")
    paths = e1.groupby(["k", "method", "seed"]).ngroups
    widths = e1.groupby(["k", "method", "seed"]).apply(lambda gg: _bracket_width(gg, TAU))
    c("body", "paths", f"all {paths} strength paths of the main sweep have non-decreasing BCE, and the bracketing grid points "
      f"are at most {np.ceil(1000 * widths.max()) / 1000:.3f} apart in BCE" if A.monotone_fraction(e1) == 1.0 else "paths")
    c("appendix", "bracket_median", f"at most {np.ceil(1000 * widths.max()) / 1000:.3f} apart in BCE (median {widths.median():.3f})")
    assert inv["n_pred_diff"].sum() == 0
    c("body", "transport_max", f"the largest logit change is {sci(inv['max_abs_dlogit'].max())} and no test prediction moves")
    c("body", "sweep_one_pair", "a single seed-strength pair of 250 differs between supports, by one test image")
    # ---- section 3.1
    floor = min(A.seed_mean_curve(e1, m, "rev_acc", k=4).query("bce <= 0.20")["val"].min() for m in ("AdamW", "Box"))
    c("body", "sparse_floor", f"stay above {int(np.floor(100 * floor))}% across the plotted range")
    piv = mt.pivot_table(index=["k", "seed"], columns="method", values="rev_acc") * 100
    inter = {}
    for a, b in (("AdamW", "SGD"), ("Box", "Ball"), ("Adam", "SGD")):
        dd = (piv.loc[196][a] - piv.loc[196][b]) - (piv.loc[4][a] - piv.loc[4][b])
        inter[a] = A.t_ci(dd.to_numpy())
    c("body", "interaction", f"changes AdamW minus SGD+L2 by {inter['AdamW'][0]:.1f} pp {ci(inter['AdamW'])} and box minus "
      f"ball by {inter['Box'][0]:.1f} pp {ci(inter['Box'])}")
    neut = A.matched(e1, TAU, metric="neut_acc").groupby(["k", "method"])["neut_acc"].mean().unstack() * 100
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    c("body", "removed_drop", f"AdamW loses about {words[round(neut.loc[4, 'AdamW'] - neut.loc[196, 'AdamW'])]} points in the dense basis")
    pr = A.matched(e1, TAU, metric="dfr_rev_acc").groupby(["k", "method"])["dfr_rev_acc"].mean().unstack()
    rv = mt.groupby(["k", "method"])["rev_acc"].mean().unstack()
    same_order = all(np.sign(pr.loc[k, a] - pr.loc[k, b]) == np.sign(rv.loc[k, a] - rv.loc[k, b])
                     for k in (4, 196) for a, b in (("AdamW", "SGD"), ("Box", "Ball")))
    c("body", "probe_order", "keeps the network's own ordering" if same_order else "probe order differs")
    c("body", "adam_moves", f"up to {int(e7[e7['method'] == 'Adam']['n_pred_diff'].max())} of 3,920 in the transport check")
    c("body", "adam_change", f"its gap to SGD+L2 changes by {inter['Adam'][0]:+.1f} pp {ci(inter['Adam'])} between the two bases")
    n_cover = n_all = 0
    for tau in A.TAUS:
        dd = A.paired_diff(A.matched(e1, tau), "Adam", "SGD", by=("k",))
        n_all += len(dd)
        n_cover += int(((dd["lo"] <= 0) & (dd["hi"] >= 0)).sum())
    c("body", "adam_cover", f"all {n_all} of its paired intervals against SGD+L2" if n_cover == n_all else "not all cover")
    # ---- section 3.2
    kz = g["core_mean_difference_pixel_basis"]
    c("body", "guess", f"has an \\ell_1/\\ell_2 ratio of {kz:.1f}")
    c("body", "guess_k", f"near k\\approx{round(kz ** 2)}")
    sw = {}
    for a, b in (("AdamW", "SGD"), ("Box", "Ball")):
        dd = A.paired_diff(mt, a, b, by=("k",)).set_index("k")
        sw[a] = (dd[dd["lo"] > 0].index.max(), dd[dd["hi"] < 0].index.min(), dd)
    c("body", "sweep_sign", f"AdamW's gap is above zero with 95% confidence up to k={sw['AdamW'][0]} and below from "
      f"k={sw['AdamW'][1]}; the box's is above zero up to k={sw['Box'][0]} and below from k={sw['Box'][1]}")
    al = A.matched(e1, TAU, metric="sc_align_mean_abs").groupby(["k", "method"])["sc_align_mean_abs"].mean().unstack()
    assert f"{al['SGD'].mean():.3f}" == f"{al['Ball'].mean():.3f}"
    dev = (al["Adam"] - al["SGD"]).abs().max()
    c("body", "align_l2", f"\\bar a={al['SGD'].mean():.3f}, at every k, and Adam+L2 stays within {np.ceil(1000 * dev) / 1000:.3f} of it")
    fr = A.matched(e1, TAU, metric="sc_align_frac_of_box_bound").groupby(["k", "method"])["sc_align_frac_of_box_bound"].mean().unstack()
    c("body", "box_on_cap", f"({100 * fr.loc[4, 'Box']:.0f}% of it)")
    cs = A.matched(e1, TAU, metric="core_sat_frac").groupby(["k", "method"])["core_sat_frac"].mean().unstack()
    c("body", "box_dense", f"to {100 * fr.loc[196, 'Box']:.0f}% of a cap it never reaches at k=196, while "
      f"{100 * cs.loc[196, 'Box']:.0f}% of the digit's weights sit at the wall")
    ok_cross = (sw["Box"][2].loc[9, "lo"] <= 0 <= sw["Box"][2].loc[9, "hi"] and sw["AdamW"][2].loc[16, "lo"] <= 0 <= sw["AdamW"][2].loc[16, "hi"]
                and abs(al.loc[9, "Box"] - al.loc[9, "SGD"]) < 0.0015 and abs(al.loc[16, "AdamW"] - al.loc[16, "SGD"]) < 0.0015)
    c("body", "crossing", "k=9 for the box and k=16 for AdamW" if ok_cross else "crossing not supported")
    c("body", "adamw_cap", f"It reaches {100 * fr.loc[4, 'AdamW']:.0f}% of its nominal cap")
    sat_tau = A.matched(e1[e1["method"] == "AdamW"], TAU, metric="sc_sat_frac")["sc_sat_frac"].max()
    c("body", "adamw_no_wall", "none of its shortcut weights comes within 10%" if sat_tau == 0 else f"sat={sat_tau}")
    # ---- section 3.3
    e2b = ball_reference_for_e2(e1, e2)
    mr = A.matched(e2b, TAU, keys=("frame", "frame_arg"))

    def rng(kind, a, b):
        dd = A.paired_diff(mr, a, b, by=("frame", "frame_arg"))
        return dd[dd["frame"] == kind]

    qs = sorted(e2["frame_arg"].unique())
    us = [g[f"shortcut_shortcut_rotation_{int(q)}"] for q in qs]
    c("body", "rot_l1", f"between {min(us):.2f} and {max(us):.2f}")
    keq = float(np.mean(us)) ** 2
    pred = {}
    for a, b in (("AdamW", "SGD"), ("Box", "Ball")):
        dd = A.paired_diff(mt, a, b, by=("k",)).set_index("k")["mean"]
        pred[a] = float(np.interp(np.log(keq), np.log(dd.index.values.astype(float)), dd.values))
    ra, rb = rng("shortcut", "AdamW", "SGD"), rng("shortcut", "Box", "Ball")
    c("body", "rot_pred", f"gives {pred['AdamW']:.1f} pp for AdamW and {pred['Box']:.1f} pp for box minus ball, and the draws give "
      f"{ra['mean'].min():.1f} to {ra['mean'].max():.1f} and {rb['mean'].min():.1f} to {rb['mean'].max():.1f}")
    kzr = [g[f"core_mean_difference_core_rotation_{int(q)}"] for q in qs]
    c("body", "rot_core_kappa", f"rises from {kz:.1f} to about {round(np.mean(kzr))}" if max(kzr) - min(kzr) < 1 else "kappa spread")
    ra, rb = rng("core", "AdamW", "SGD"), rng("core", "Box", "Ball")
    c("body", "rot_core_gaps", f"to about {round(ra['mean'].mean()):+d} pp for AdamW and {round(rb['mean'].mean()):+d} pp for the box")
    rb = rng("full", "Box", "Ball")
    c("body", "rot_full_box", "with every one of the five intervals containing zero"
      if ((rb["lo"] <= 0) & (rb["hi"] >= 0)).all() else "box full not all cover")
    ra = rng("full", "AdamW", "SGD")
    c("body", "rot_full_adamw", f"AdamW keeps {ra['mean'].min():+.1f} to {ra['mean'].max():+.1f} pp over SGD+L2"
      if (ra["lo"] > 0).all() else "adamw full not all above zero")
    pf = mr[mr["frame"] == "full"].pivot_table(index=["frame_arg", "seed"], columns="method", values="rev_acc") * 100
    pooled = A.t_ci((pf["AdamW"] - pf["Adam"]).groupby(level="seed").mean().to_numpy())
    c("body", "rot_full_vs_adam", f"{pooled[0]:+.1f} pp {ci(pooled)} over Adam+L2 when the five draws are pooled within each seed")
    rl = rng("full", "Adam", "SGD")
    c("body", "rot_full_adaml2", f"Adam+L2 sits about {words[round(rl['mean'].mean())]} points above SGD+L2 with every interval containing zero"
      if ((rl["lo"] <= 0) & (rl["hi"] >= 0)).all() else "adam full not all cover")
    # ---- section 3.4
    sm = e3.groupby(["k", "method", "param"])[["rev_acc", "neut_acc", "flip_rate"]].mean()
    c("body", "neg_range", f"stays between {100 * sm['rev_acc'].min():.1f}% and {100 * sm['rev_acc'].max():.1f}%")
    m4 = A.matched(e4, TAU)
    m5 = A.matched(e5, TAU, keys=("steps", "lr_mult", "k"))
    ahead = [contrast(m4, "AdamW", "SGD", ("k",), k=4)[0]] + [
        contrast(m5, "AdamW", "SGD", ("steps", "lr_mult", "k"), steps=s_, lr_mult=l_, k=4)[0] for s_, l_ in ((1500, 0.5), (1500, 2.0), (3000, 1.0))]
    behind = [-contrast(m4, "AdamW", "SGD", ("k",), k=196)[0]] + [
        -contrast(m5, "AdamW", "SGD", ("steps", "lr_mult", "k"), steps=s_, lr_mult=l_, k=196)[0] for s_, l_ in ((1500, 0.5), (1500, 2.0), (3000, 1.0))]
    c("body", "controls", f"between {int(np.floor(min(ahead)))} and {int(np.ceil(max(ahead)))} pp ahead of SGD+L2 on four coordinates "
      f"and between {int(np.floor(min(behind)))} and {int(np.ceil(max(behind)))} pp behind on 196")
    vv = e6[e6["variant"] == "full_imbalanced"].groupby("method")
    rvv = vv["rev_acc"].agg(["mean", "std"]) * 100
    c("body", "vasudeva", f"{rvv.loc['SGD', 'mean']:.1f}% reversed-patch accuracy for SGD and {rvv.loc['Adam', 'mean']:.1f}% for Adam")
    # ---- appendix
    aw = e1[(e1["method"] == "AdamW") & (e1["param"] > 0)]
    exc = aw[aw["norm_inf"] > 1 / aw["param"]]
    c("appendix", "adamw_nominal", f"{len(exc)} of the {len(aw):,} AdamW endpoints with \\lambda>0 in the sweep exceed it somewhere "
      f"in W, by at most {100 * ((exc['norm_inf'] * exc['param']) - 1).max():.0f}%")
    counts = {n_: len(d[n_]) for n_ in ("e1_support_sweep", "e2_rotations", "e3_negative_control", "e4_trainable_head",
                                         "e5_sensitivity", "e6_vasudeva_replication", "e7_transport_identity")}
    n_fits = sum(v for k_, v in counts.items() if k_ != "e7_transport_identity") + counts["e7_transport_identity"] // 5 * 6
    c("appendix", "run_counts", f"{counts['e1_support_sweep']:,} for the sweep, {counts['e2_rotations']:,} for the random orthogonal maps, "
      f"{counts['e3_negative_control']:,} for the negative control, {counts['e4_trainable_head']:,} for the trainable second layer, "
      f"{counts['e5_sensitivity']:,} for the step-size and horizon check and {counts['e6_vasudeva_replication']:,} for the replication, "
      f"plus {counts['e7_transport_identity']:,} comparisons in the transport check, which trains "
      f"{counts['e7_transport_identity'] // 5 * 6:,} networks. One pass of the suite therefore trains {n_fits:,} networks")
    meta = json.loads((ROOT / "results" / "run_metadata.json").read_text())
    total = sum(v for k_, v in meta.items() if k_.endswith("_seconds"))
    c("appendix", "runtime", f"the recorded stage timings add up to {total / 60:.0f} minutes")
    sgd7, ball7 = e7[e7["method"] == "SGD"], e7[e7["method"] == "Ball"]
    c("appendix", "transport_detail", f"is {sci(sgd7['max_abs_dlogit'].max())} and {sci(ball7['max_abs_dlogit'].max())} (logits reach "
      f"{inv['max_abs_logit'].max():.1f} in magnitude), the transported weights agree to {sci(inv['max_abs_dW_transported'].max())}")
    for m, lab in (("Adam", "Adam+L2 changes between"), ("AdamW", "AdamW between"), ("Box", "the box between")):
        sub = e7[e7["method"] == m]["n_pred_diff"]
        c("appendix", f"transport_{m}", f"{lab} {sub.min():,} and {sub.max():,}")
    sweep_bce = max(e1[e1["method"] == m].groupby(["seed", "param"])["train_bce"].agg(lambda s: s.max() - s.min()).max()
                    for m in ("SGD", "Ball"))
    c("appendix", "sweep_bce", f"to within {sci(sweep_bce)}")
    sp = e1[e1["method"] == "SGD"].groupby(["seed", "param"])["rev_acc"].agg(lambda s: s.max() - s.min())
    (seed6, lam), = sp[sp > 0].index.tolist()
    c("appendix", "sweep_pair", f"(SGD+L2, seed {seed6}, \\lambda={lam:.2f})")
    run_max = e3.loc[e3["flip_rate"].idxmax()]
    c("appendix", "neg_runs", f"from {100 * e3['rev_acc'].min():.1f}% to {100 * e3['rev_acc'].max():.1f}% reversed accuracy, and the "
      f"largest share of changed predictions in a single run is {100 * run_max['flip_rate']:.1f}% "
      f"({round(run_max['flip_rate'] * 1960)} of 1,960 images, {run_max['method']}, k={int(run_max['k'])}, \\lambda={run_max['param']:.0f})")
    c("appendix", "neg_adamw_dense", f"({100 * sm.loc[(196, 'AdamW', 30.0), 'neut_acc']:.1f}% on average) while keeping "
      f"{100 * sm.loc[(196, 'AdamW', 30.0), 'rev_acc']:.1f}%")
    c("appendix", "vasudeva_sd", f"{rvv.loc['SGD', 'mean']:.1f}\\pm{rvv.loc['SGD', 'std']:.1f}% reversed-patch accuracy for SGD and "
      f"{rvv.loc['Adam', 'mean']:.1f}\\pm{rvv.loc['Adam', 'std']:.1f}% for Adam")
    c("appendix", "vasudeva_gap", f"our Adam figure is {rvv.loc['Adam', 'mean'] - 86.0:.1f} points higher")
    st = vv["steps"].agg(["mean", "std"])
    c("appendix", "vasudeva_steps", f"{st.loc['SGD', 'mean']:,.0f}\\pm{st.loc['SGD', 'std']:.0f} steps and Adam after "
      f"{st.loc['Adam', 'mean']:.0f}\\pm{st.loc['Adam', 'std']:.0f}")
    bal = e6[e6["variant"] == "balanced_6000"].groupby("method")["rev_acc"].mean() * 100
    c("appendix", "vasudeva_bal", f"the figures are {bal.loc['SGD']:.1f}% and {bal.loc['Adam']:.1f}%")
    nn = e6[e6["variant"] == "full_imbalanced"][["n_train", "n_test"]].iloc[0]
    c("appendix", "vasudeva_n", f"full training set ({int(nn['n_train']):,} images) and test set ({int(nn['n_test']):,})")
    c("appendix", "kappa_table", f"In the pixel basis \\kappa_z={kz:.2f}")
    return C


def readme_claims(d):
    """Numbers quoted in README.md (unicode minus signs normalised)."""
    e1, e2 = d["e1_support_sweep"], d["e2_rotations"]
    mt = A.matched(e1, TAU)
    R = []
    for a, b, lab in (("AdamW", "SGD", "AdamW - SGD+L2"), ("Box", "Ball", "(same SGD)"), ("Adam", "SGD", "Adam+L2 - SGD+L2")):
        cells = []
        for k in (4, 196):
            m_, lo, hi, _ = contrast(mt, a, b, ("k",), k=k)
            cells.append(f"{m_:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        R.append((f"readme_{a}", f"{lab} | {cells[0]} | {cells[1]} |"))
    e2b = ball_reference_for_e2(e1, e2)
    mr = A.matched(e2b, TAU, keys=("frame", "frame_arg"))
    dd = A.paired_diff(mr, "AdamW", "SGD", by=("frame", "frame_arg"))
    full = dd[dd["frame"] == "full"]["mean"]
    R.append(("readme_full_adamw", f"AdamW keeps {full.min():+.1f} to {full.max():+.1f} pp"))
    n_rows = sum(len(d[n_]) for n_ in ("e1_support_sweep", "e2_rotations", "e3_negative_control", "e4_trainable_head",
                                       "e5_sensitivity", "e6_vasudeva_replication", "e7_transport_identity"))
    R.append(("readme_runs", f"{n_rows + len(d['e7_transport_identity']) // 5:,} short CPU training runs, {n_rows:,} result rows"))
    return R


# ---------------------------------------------------------------------------
def bookkeeping(d):
    out = []
    e1 = d["e1_support_sweep"]
    out.append(("E1 rows", len(e1), 8280))
    out.append(("E2 rows", len(d["e2_rotations"]), 8550))
    out.append(("E3 rows", len(d["e3_negative_control"]), 300))
    out.append(("E4 rows", len(d["e4_trainable_head"]), 840))
    out.append(("E5 rows", len(d["e5_sensitivity"]), 1320))
    out.append(("E6 rows", len(d["e6_vasudeva_replication"]), 20))
    out.append(("E7 rows", len(d["e7_transport_identity"]), 250))
    out.append(("E1 monotone loss paths", A.monotone_fraction(e1), 1.0))
    out.append(("E2 monotone loss paths", A.monotone_fraction(d["e2_rotations"], keys=("frame", "frame_arg")), 1.0))
    out.append(("E1 missing interpolations at 0.06/0.10/0.14",
                sum(int(A.matched(e1, t)["rev_acc"].isna().sum()) for t in A.TAUS), 0))
    out.append(("E2 missing interpolations at 0.10",
                int(A.matched(d["e2_rotations"], TAU, keys=("frame", "frame_arg"))["rev_acc"].isna().sum()), 0))
    # SGD+L2 and the ball across supports: all accuracies agree except one pair (one reversed image)
    n_diff = 0
    for m in ("SGD", "Ball"):
        sub = e1[e1["method"] == m]
        for col in ("same_acc", "neut_acc", "rev_acc"):
            sp = sub.groupby(["seed", "param"])[col].agg(lambda s: s.max() - s.min())
            n_diff += int((sp > 0).sum())
            out.append((f"{m}: largest spread across k of {col}, in test images", int(round(sp.max() * 1960)),
                        1 if (m, col) == ("SGD", "rev_acc") else 0))
    out.append(("seed-strength pairs (of 250) with any accuracy difference across k", n_diff, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-tables", action="store_true")
    args = ap.parse_args()
    d = load_all()
    ok = True

    tabs = build_tables(d)
    TABLES.mkdir(parents=True, exist_ok=True)
    if args.write_tables:
        for name, body in tabs.items():
            (TABLES / name).write_text(body)
    print("== tables regenerated from CSVs versus paper/tables/")
    for name, body in tabs.items():
        p = TABLES / name
        same = p.exists() and p.read_text() == body
        ok &= same
        print(f"  [{'PASS' if same else 'FAIL'}] {name}")

    print("== bookkeeping")
    for name, got, want in bookkeeping(d):
        good = (abs(got - want) < 1e-12) if isinstance(want, float) else (got == want)
        ok &= bool(good)
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: {got} (expected {want})")

    print("== numbers quoted in the text, checked in the file where they appear")
    flat = {}
    for key in ("abstract", "body", "appendix"):
        t = (SECTIONS / f"{key}.tex").read_text()
        t = t.replace("~", " ").replace("$", "").replace("{,}", ",").replace("\\%", "%")
        t = t.replace("\\mathrm", "").replace("--", "-")
        flat[key] = re.sub(r"\s+", " ", t)
    for where, name, val in claims(d):
        v = val.replace("$", "").replace("--", "-")
        hit = v in flat[where]
        ok &= hit
        print(f"  [{'PASS' if hit else 'MISS'}] {where}/{name}: {val}")
    print("== numbers quoted in README.md")
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text().replace("\u2212", "-").replace("$", "") if readme_path.exists() else ""
    readme = re.sub(r"[ \t]+", " ", readme)
    for name, val in (readme_claims(d) if readme_path.exists() else []):
        hit = val in readme
        ok &= hit
        print(f"  [{'PASS' if hit else 'MISS'}] {name}: {val}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
