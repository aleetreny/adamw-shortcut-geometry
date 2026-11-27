"""Recompute every table and every number quoted in the paper from results/*.csv, without retraining.

    python experiments/audit_tables.py                 # verify (exit code 1 on any mismatch)
    python experiments/audit_tables.py --write-tables  # regenerate paper/tables/*.tex from the CSVs, then verify

Checks
  1. Each LaTeX table in paper/tables/ is byte-identical to the one regenerated from the CSVs.
  2. Each number quoted in the running text of paper/sections/*.tex (CLAIMS below) equals the
     value recomputed from the CSVs at the printed precision, and appears in the text.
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
def claims(d):
    """(claim id, exact string as it appears in the flattened paper text), recomputed from the CSVs."""
    e1, e2, e3 = d["e1_support_sweep"], d["e2_rotations"], d["e3_negative_control"]
    e4, e5, e6, e7 = d["e4_trainable_head"], d["e5_sensitivity"], d["e6_vasudeva_replication"], d["e7_transport_identity"]
    g = d["core_geometry"].set_index("direction")["l1_over_l2"]
    C = []

    def c(name, val):
        C.append((name, val))

    def sci(x):
        m, e = f"{x:.1e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"

    mt = A.matched(e1, TAU)
    # Figure 1 / Section 3.1
    sgd0 = A.seed_mean_curve(e1, "SGD", "rev_acc", k=4)
    lo_l2 = min(A.seed_mean_curve(e1, m, "rev_acc", k=4)["val"].min() for m in ("SGD", "Ball"))
    c("l2_curve_from_to", f"falls from {100 * sgd0['val'].iloc[0]:.1f}% to {100 * lo_l2:.1f}%")
    floor = min(A.seed_mean_curve(e1, m, "rev_acc", k=4)["val"].min() for m in ("AdamW", "Box"))
    c("sparse_floor", f"never fall below {100 * floor:.1f}%")
    for k, sign in ((4, "+"), (196, "")):
        for a, b in (("AdamW", "SGD"), ("Box", "Ball")):
            m_, lo, hi, _ = contrast(mt, a, b, ("k",), k=k)
            c(f"gap_{a}_{b}_k{k}", f"{abs(m_):.1f} pp")
            c(f"gapci_{a}_{b}_k{k}", f"[{lo:+.1f}, {hi:+.1f}]".replace("+", "+"))
    neut = A.matched(e1, TAU, metric="neut_acc").groupby(["k", "method"])["neut_acc"].mean().unstack() * 100
    c("adamw_removed", f"drops from {neut.loc[4, 'AdamW']:.1f}% to {neut.loc[196, 'AdamW']:.1f}%")
    pr = A.matched(e1, TAU, metric="dfr_rev_acc").groupby(["k", "method"])["dfr_rev_acc"].mean().unstack() * 100
    c("probe_adamw", f"recovers {pr.loc[4, 'AdamW']:.1f}% reversed accuracy")
    c("probe_adamw_dense", f"{pr.loc[196, 'AdamW']:.1f}% in the dense one, against {pr.loc[4, 'SGD']:.1f}% for SGD+L2")
    assert f"{pr.loc[4, 'SGD']:.1f}" == f"{pr.loc[196, 'SGD']:.1f}"  # same to the printed precision
    piv = mt.groupby(["k", "method"])["rev_acc"].mean().unstack() * 100
    c("adam_l2_levels", f"at {piv.loc[4, 'Adam']:.1f}% and {piv.loc[196, 'Adam']:.1f}%")
    c("adam_l2_pred_changes", f"up to {int(e7[e7['method'] == 'Adam']['n_pred_diff'].max())} of 3,920")
    n_cover = 0
    n_all = 0
    for tau in A.TAUS:
        dd = A.paired_diff(A.matched(e1, tau), "Adam", "SGD", by=("k",))
        n_all += len(dd)
        n_cover += int(((dd["lo"] <= 0) & (dd["hi"] >= 0)).sum())
    c("adam_l2_cover", f"all {n_all} of its paired intervals" if n_cover == n_all else f"{n_cover} of {n_all}")
    flips = []
    for tau in A.TAUS:
        dd = A.paired_diff(A.matched(e1, tau), "AdamW", "SGD", by=("k",)).set_index("k")
        flips.append(dd.loc[4, "lo"] > 0 and dd.loc[196, "hi"] < 0)
    c("adamw_flip_all_tau", "AdamW's gap changes sign between k=4 and k=196 at all three losses" if all(flips) else "no")
    # Section 3.2
    for a, b, lab in (("AdamW", "SGD", "AdamW minus SGD+L2 starts at"), ("Box", "Ball", None)):
        dd = A.paired_diff(mt, a, b, by=("k",)).set_index("k")
        pos = dd[dd["lo"] > 0].index.max()
        neg = dd[dd["hi"] < 0].index.min()
        if lab:
            c(f"sweep_{a}_k1", f"{lab} {dd.loc[1, 'mean']:+.1f} pp")
            c(f"sweep_{a}_sign", f"up to k={pos}, and is below zero from k={neg}")
        else:
            c(f"sweep_{a}_sign", f"above zero up to k={pos} and below from k={neg}")
    al = A.matched(e1, TAU, metric="sc_align_mean_abs").groupby(["k", "method"])["sc_align_mean_abs"].mean().unstack()
    l2 = al[["SGD", "Ball", "Adam"]]
    assert l2.max().max() - l2.min().min() < 0.0025
    c("align_l2", f"reach \\bar a={al['SGD'].mean():.3f} at every k")
    fr = A.matched(e1, TAU, metric="sc_align_frac_of_box_bound").groupby(["k", "method"])["sc_align_frac_of_box_bound"].mean().unstack()
    c("box_on_cap", f"({100 * fr.loc[4, 'Box']:.0f}% of the cap at k=4) and holds \\bar a to {al.loc[4, 'Box']:.3f}")
    c("box_dense", f"growing to {al.loc[196, 'Box']:.3f} at k=196, at {100 * fr.loc[196, 'Box']:.0f}% of a cap")
    cs = A.matched(e1, TAU, metric="core_sat_frac").groupby(["k", "method"])["core_sat_frac"].mean().unstack()
    c("box_core_wall", f"By then {100 * cs.loc[196, 'Box']:.0f}% of the box network's digit weights")
    gp = {a: A.paired_diff(mt, a, b, by=("k",)).set_index("k")["mean"] for a, b in (("AdamW", "SGD"), ("Box", "Ball"))}
    c("crossing", f"{al.loc[9, 'Box']:.3f} at k=9 for the box and {al.loc[16, 'AdamW']:.3f} at k=16 for AdamW")
    c("crossing_gap", f"at {gp['Box'].loc[9]:+.1f} and {gp['AdamW'].loc[16]:+.1f} pp")
    c("adamw_align", f"Its \\bar a is {al.loc[4, 'AdamW']:.3f} at k=4 and {al.loc[196, 'AdamW']:.3f} at k=196, at "
                     f"{100 * fr.loc[4, 'AdamW']:.0f}% and {100 * fr.loc[196, 'AdamW']:.0f}%")
    sat_tau = A.matched(e1[e1["method"] == "AdamW"], TAU, metric="sc_sat_frac")["sc_sat_frac"].max()
    c("adamw_no_wall", "At this loss none of its shortcut weights comes within 10%" if sat_tau == 0 else f"sat={sat_tau}")
    sw = e1[e1["method"] == "AdamW"].groupby(["k", "param"]).agg(sat=("sc_sat_frac", "mean"), bce=("train_bce", "mean"))
    sw = sw[sw["sat"] > 0].reset_index()
    c("adamw_wall_where", f"at training BCE of {np.floor(100 * sw['bce'].min()) / 100:.2f} or more and k\le{int(sw['k'].max())}")
    # Section 3.3
    e2b = ball_reference_for_e2(e1, e2)
    mr = A.matched(e2b, TAU, keys=("frame", "frame_arg"))

    def rng(kind, a, b):
        dd = A.paired_diff(mr, a, b, by=("frame", "frame_arg"))
        return dd[dd["frame"] == kind]

    qs = sorted(e2["frame_arg"].unique())
    us = [g[f"shortcut_shortcut_rotation_{int(q)}"] for q in qs]
    c("rot_shortcut_l1", f"between {min(us):.2f} and {max(us):.2f}")
    keq = float(np.mean(us)) ** 2
    pred = {}
    for a, b in (("AdamW", "SGD"), ("Box", "Ball")):
        dd = A.paired_diff(mt, a, b, by=("k",)).set_index("k")["mean"]
        pred[a] = float(np.interp(np.log(keq), np.log(dd.index.values.astype(float)), dd.values))
    c("rot_shortcut_pred", f"predicts gaps of {pred['AdamW']:.1f} pp for AdamW and {pred['Box']:.1f} pp for box minus ball")
    ra, rb = rng("shortcut", "AdamW", "SGD"), rng("shortcut", "Box", "Ball")
    c("rot_shortcut_obs", f"give {ra['mean'].min():.1f} to {ra['mean'].max():.1f} and {rb['mean'].min():.1f} to {rb['mean'].max():.1f}")
    kz = [g[f"core_mean_difference_core_rotation_{int(q)}"] for q in qs]
    c("rot_core_kappa", f"rises from {g['core_mean_difference_pixel_basis']:.1f} to between {min(kz):.2f} and {max(kz):.2f}")
    ra, rb = rng("core", "AdamW", "SGD"), rng("core", "Box", "Ball")
    c("rot_core_adamw", f"to between {ra['mean'].min():+.1f} and {ra['mean'].max():+.1f} pp")
    c("rot_core_box", f"box minus ball to between {rb['mean'].min():+.1f} and {rb['mean'].max():+.1f} pp")
    rb = rng("full", "Box", "Ball")
    cover = bool(((rb["lo"] <= 0) & (rb["hi"] >= 0)).all())
    c("rot_full_box", f"lies between {rb['mean'].min():.1f} and {rb['mean'].max():+.1f} pp, and every one of its five intervals contains zero"
      if cover else "box intervals do not all contain zero")
    ra = rng("full", "AdamW", "SGD")
    c("rot_full_adamw", f"keeps {ra['mean'].min():+.1f} to {ra['mean'].max():+.1f} pp over SGD+L2, with every interval above zero"
      if (ra["lo"] > 0).all() else "adamw full intervals not all above zero")
    rl = rng("full", "Adam", "SGD")
    c("rot_full_adaml2", f"sits at {rl['mean'].min():+.1f} to {rl['mean'].max():+.1f} pp with every interval containing zero"
      if ((rl["lo"] <= 0) & (rl["hi"] >= 0)).all() else "adam full intervals do not all contain zero")
    # Lemma paragraph and Appendix C (transport)
    inv = e7[e7["method"].isin(["SGD", "Ball"])]
    c("transport_max", f"largest logit change is {sci(inv['max_abs_dlogit'].max())} and no test prediction changes"
      if inv["n_pred_diff"].sum() == 0 else "predictions changed")
    c("transport_sgd_ball", f"is {sci(e7[e7['method'] == 'SGD']['max_abs_dlogit'].max())} and {sci(e7[e7['method'] == 'Ball']['max_abs_dlogit'].max())}"
                            f" (logits reach {inv['max_abs_logit'].max():.1f} in magnitude), the transported weights agree to {sci(inv['max_abs_dW_transported'].max())}")
    for m, lab in (("Adam", "Adam+L2 changes between"), ("AdamW", "AdamW between"), ("Box", "the box between")):
        sub = e7[e7["method"] == m]["n_pred_diff"]
        c(f"transport_{m}", f"{lab} {sub.min():,} and {sub.max():,}")
    sweep_bce = max(e1[e1["method"] == m].groupby(["seed", "param"])["train_bce"].agg(lambda s: s.max() - s.min()).max()
                    for m in ("SGD", "Ball"))
    c("sweep_bce_agree", f"to within {sci(sweep_bce)}")
    # Section 3.4 controls
    sm = e3.groupby(["k", "method", "param"])[["rev_acc", "neut_acc", "flip_rate"]].mean()
    c("neg_range", f"between {100 * sm['rev_acc'].min():.1f}% and {100 * sm['rev_acc'].max():.1f}%, with at most {100 * sm['flip_rate'].max():.1f}%")
    c("neg_adamw_dense", f"({100 * sm.loc[(196, 'AdamW', 30.0), 'neut_acc']:.1f}%) while keeping {100 * sm.loc[(196, 'AdamW', 30.0), 'rev_acc']:.1f}%")
    m4 = A.matched(e4, TAU)
    h4 = contrast(m4, "AdamW", "SGD", ("k",), k=4)[0]
    h196 = contrast(m4, "AdamW", "SGD", ("k",), k=196)[0]
    c("head", f"at {h4:+.1f} and {h196:.1f} pp")
    m5 = A.matched(e5, TAU, keys=("steps", "lr_mult", "k"))
    v = {k: [contrast(m5, "AdamW", "SGD", ("steps", "lr_mult", "k"), steps=s, lr_mult=l, k=k)[0]
             for s, l in ((1500, 0.5), (1500, 2.0), (3000, 1.0))] for k in (4, 196)}
    c("sens", f"gaps of {min(v[4]):+.1f} to {max(v[4]):+.1f} pp and {min(v[196]):.1f} to {max(v[196]):.1f} pp")
    vv = e6[e6["variant"] == "full_imbalanced"].groupby("method")
    rv = vv["rev_acc"].agg(["mean", "std"]) * 100
    c("vasudeva_main", f"{rv.loc['SGD', 'mean']:.1f}% reversed-patch accuracy for SGD and {rv.loc['Adam', 'mean']:.1f}% for Adam")
    c("vasudeva_sd", f"{rv.loc['SGD', 'mean']:.1f}\\pm{rv.loc['SGD', 'std']:.1f}% reversed-patch accuracy for SGD and "
                     f"{rv.loc['Adam', 'mean']:.1f}\\pm{rv.loc['Adam', 'std']:.1f}% for Adam")
    st = vv["steps"].agg(["mean", "std"])
    c("vasudeva_steps", f"{st.loc['SGD', 'mean']:,.0f}\\pm{st.loc['SGD', 'std']:.0f} steps and Adam after {st.loc['Adam', 'mean']:.0f}\\pm{st.loc['Adam', 'std']:.0f}")
    bal = e6[e6["variant"] == "balanced_6000"].groupby("method")["rev_acc"].mean() * 100
    c("vasudeva_bal", f"the figures are {bal.loc['SGD']:.1f}% and {bal.loc['Adam']:.1f}%")
    n = e6[e6["variant"] == "full_imbalanced"][["n_train", "n_test"]].iloc[0]
    c("vasudeva_n", f"full training set ({int(n['n_train']):,} images) and test set ({int(n['n_test']):,})")
    # Section 2 and Appendix A bookkeeping quoted in the text
    paths = e1.groupby(["k", "method", "seed"]).ngroups
    c("paths", f"all {paths} strength paths of the main sweep have non-decreasing BCE" if A.monotone_fraction(e1) == 1.0 else "paths")
    c("kappa_pixel_table", f"In the pixel basis \\kappa_z={g['core_mean_difference_pixel_basis']:.2f}")
    counts = {n_: len(d[n_]) for n_ in ("e1_support_sweep", "e2_rotations", "e3_negative_control", "e4_trainable_head",
                                         "e5_sensitivity", "e6_vasudeva_replication", "e7_transport_identity")}
    c("run_counts", f"The sweep has {counts['e1_support_sweep']:,} runs, the random orthogonal maps {counts['e2_rotations']:,}, "
                    f"the negative control {counts['e3_negative_control']:,}, the trainable second layer {counts['e4_trainable_head']:,}, "
                    f"the step-size and horizon check {counts['e5_sensitivity']:,}, the replication {counts['e6_vasudeva_replication']:,} "
                    f"and the transport check {counts['e7_transport_identity']:,}")
    import json
    meta = json.loads((ROOT / "results" / "run_metadata.json").read_text())
    total = sum(v for k_, v in meta.items() if k_.endswith("_seconds"))
    c("runtime", f"the whole suite took {total / 60:.0f} minutes")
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
    R.append(("readme_runs", f"{n_rows:,} short CPU runs"))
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

    print("== numbers quoted in the text (paper/sections/*.tex)")
    text = "\n".join(p.read_text() for p in sorted(SECTIONS.glob("*.tex"))) if SECTIONS.exists() else ""
    flat = text.replace("~", " ").replace("$", "").replace("{,}", ",").replace("\\%", "%")
    flat = flat.replace("\\mathrm", "").replace("--", "-")
    flat = re.sub(r"\s+", " ", flat)
    for name, val in claims(d):
        v = val.replace("$", "").replace("--", "-")
        hit = v in flat
        ok &= hit
        print(f"  [{'PASS' if hit else 'MISS'}] {name}: {val}")
    print("== numbers quoted in README.md")
    readme = (ROOT / "README.md").read_text().replace("\u2212", "-").replace("$", "")
    readme = re.sub(r"[ \t]+", " ", readme)
    for name, val in readme_claims(d):
        hit = val in readme
        ok &= hit
        print(f"  [{'PASS' if hit else 'MISS'}] {name}: {val}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
