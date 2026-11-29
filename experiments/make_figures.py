"""Vector figures for the paper (PDF, embedded TrueType fonts), written to figures/ and paper/figures/.

    python experiments/make_figures.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = [ROOT / "figures", ROOT / "paper" / "figures"]

INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
COL = {"SGD": "#191919", "Adam": "#9c9c9c", "AdamW": "#257de0", "Ball": "#00b894", "Box": "#f47230"}
STYLE = {
    "SGD": dict(ls="-", marker="o"),
    "Adam": dict(ls="--", marker=None),
    "AdamW": dict(ls="-", marker="s"),
    "Ball": dict(ls=":", marker=None),
    "Box": dict(ls="-", marker="^"),
}
NAME = {"SGD": "SGD+L2", "Adam": "Adam+L2", "AdamW": "AdamW", "Ball": r"SGD, $\ell_2$ ball", "Box": r"SGD, $\ell_\infty$ box"}

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.6, "lines.solid_capstyle": "round",
})


def _grid(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for d in OUT:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_curves(e1):
    """Reversed-shortcut accuracy against training BCE, sparse versus dense shortcut."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.62), sharey=True)
    for ax, k, title in ((axes[0], 4, r"(a) shortcut on $k=4$ coordinates"),
                         (axes[1], 196, r"(b) same $\ell_2$ norm on $k=196$ coordinates")):
        for m in ("Adam", "SGD", "Ball", "Box", "AdamW"):
            c = A.seed_mean_curve(e1, m, "rev_acc", k=k)
            c = c[(c["bce"] >= 0.015) & (c["bce"] <= 0.20)]
            kw = dict(color=COL[m], label=NAME[m], markeredgecolor="white", markeredgewidth=0.4)
            if m == "Adam":
                ax.plot(c["bce"], 100 * c["val"], ls=(0, (4, 2)), lw=1.0, zorder=2, **kw)
            elif m == "Ball":
                ax.plot(c["bce"], 100 * c["val"], ls="none", marker="D", ms=2.6, zorder=4,
                        color=COL[m], label=NAME[m], markeredgewidth=0)
            else:
                ax.plot(c["bce"], 100 * c["val"], ls="-", lw=1.4, marker=STYLE[m]["marker"], ms=3.4,
                        zorder=3, **kw)
        ax.axvline(A.TAU_MAIN, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("training BCE")
        ax.set_xlim(0.015, 0.20)
        ax.set_ylim(0, 100)
        _grid(ax)
    axes[0].set_ylabel("accuracy, shortcut reversed (%)")
    h, l = axes[1].get_legend_handles_labels()
    order = [l.index(n) for n in (NAME["SGD"], NAME["Ball"], NAME["Adam"], NAME["AdamW"], NAME["Box"])]
    axes[1].legend([h[i] for i in order], [l[i] for i in order], loc="upper right",
                   frameon=False, handlelength=2.0, borderaxespad=0.2, labelspacing=0.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig1_curves")


def _ref_ball(e1, e2):
    """Ball runs from the reference frame, re-labelled into every E2 frame (Lemma 1)."""
    ball = e1[(e1["k"] == 4) & (e1["method"] == "Ball")]
    parts = [e2]
    for (kind, q), _ in e2.groupby(["frame", "frame_arg"]):
        b = ball.copy()
        b["frame"], b["frame_arg"] = kind, q
        parts.append(b)
    import pandas as pd
    return pd.concat(parts, ignore_index=True)


PAIRS = (("AdamW", "SGD", COL["AdamW"], "s", r"AdamW $-$ SGD+L2"),
         ("Box", "Ball", COL["Box"], "^", r"$\ell_\infty$ box $-$ $\ell_2$ ball"))


def fig_sweep(e1, e2, geom):
    """(a) loss-matched gap against support k; (b) alignment with the shortcut; (c) random orthogonal maps."""
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(6.0, 1.62), gridspec_kw=dict(width_ratios=[1.12, 1.0, 1.0]))
    tau = A.TAU_MAIN
    mt = A.matched(e1, tau)
    e2b = _ref_ball(e1, e2)
    mr = A.matched(e2b, tau, keys=("frame", "frame_arg"))
    g = geom.set_index("direction")["l1_over_l2"]
    ks = np.array(sorted(e1["k"].unique()), dtype=float)

    # (a) gap against k, with random dense shortcut directions at k = ||u||_1^2
    for a, b, col, mk, lab in PAIRS:
        d = A.paired_diff(mt, a, b, by=("k",))
        ax.fill_between(d["k"], d["lo"], d["hi"], color=col, alpha=0.13, lw=0, zorder=1)
        ax.plot(d["k"], d["mean"], color=col, lw=1.3, marker=mk, ms=3.4, markeredgecolor="white",
                markeredgewidth=0.4, label=lab, zorder=3)
        dr = A.paired_diff(mr[mr["frame"] == "shortcut"], a, b, by=("frame_arg",))
        keq = np.array([g[f"shortcut_shortcut_rotation_{int(q)}"] ** 2 for q in dr["frame_arg"]])
        ax.scatter(keq, dr["mean"], marker=mk, s=30, facecolors="white", edgecolors=col, linewidths=1.1, zorder=5)
    ax.axhline(0, color=INK2, lw=0.6, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 196])
    ax.set_xticklabels(["1", "4", "16", "64", "196"])
    ax.minorticks_off()
    ax.set_xlabel(r"shortcut support $k$")
    ax.set_ylabel(r"gap in reversed accuracy (pp)")
    ax.set_title("(a) loss-matched gap", loc="left", color=INK)
    ax.set_ylim(-33, 66)
    ax.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.6, borderaxespad=0.1)
    _grid(ax)

    # (b) alignment of hidden units with the shortcut, and the box's cap B sqrt(k)
    al = A.matched(e1, tau, metric="sc_align_mean_abs").groupby(["k", "method"])["sc_align_mean_abs"].mean().unstack()
    rad = A.matched(e1[e1["method"] == "Box"], tau, metric="param").groupby("k")["param"].mean()
    bx.plot(ks, al["SGD"].loc[ks].to_numpy(), color=COL["SGD"], lw=1.3, marker="o", ms=3.0,
            markeredgecolor="white", markeredgewidth=0.4, label="SGD+L2", zorder=3)
    bx.plot(ks, al["Adam"].loc[ks].to_numpy(), color=COL["Adam"], lw=1.1, ls=(0, (3, 2)), label="Adam+L2", zorder=4)
    bx.plot(ks, al["AdamW"].loc[ks].to_numpy(), color=COL["AdamW"], lw=1.3, marker="s", ms=3.0,
            markeredgecolor="white", markeredgewidth=0.4, label="AdamW", zorder=3)
    bx.plot(ks, al["Box"].loc[ks].to_numpy(), color=COL["Box"], lw=1.3, marker="^", ms=3.4,
            markeredgecolor="white", markeredgewidth=0.4, label=r"$\ell_\infty$ box", zorder=3)
    bx.plot(ks, rad.loc[ks].to_numpy() * np.sqrt(ks), color=COL["Box"], lw=0.9, ls=(0, (1.5, 1.5)), zorder=2)
    bx.text(20, 0.192, r"box cap $B\sqrt{k}$", color=COL["Box"], fontsize=6.3, ha="right", va="top")
    bx.set_xscale("log", base=2)
    bx.set_xticks([1, 4, 16, 64, 196])
    bx.set_xticklabels(["1", "4", "16", "64", "196"])
    bx.minorticks_off()
    bx.set_ylim(0, 0.2)
    bx.set_xlabel(r"shortcut support $k$")
    bx.set_ylabel(r"alignment $\bar a$")
    bx.set_title("(b) alignment with shortcut", loc="left", color=INK)
    bx.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.0, handlelength=1.3, borderaxespad=0.1,
              labelspacing=0.25, handletextpad=0.4, columnspacing=0.8)
    _grid(bx)

    # (c) random orthogonal maps of one block or of the whole input, from k = 4
    cats = [("reference", "none ($k=4$)"), ("core", "digit block"), ("shortcut", "shortcut block"), ("full", "whole input")]
    ys = np.arange(len(cats))[::-1].astype(float)
    for (a, b, col, mk, lab), off in zip(PAIRS, (0.13, -0.13)):
        for y, (kind, _) in zip(ys, cats):
            if kind == "reference":
                r = A.paired_diff(mt[mt["k"] == 4], a, b, by=("k",)).iloc[0]
                m, lo, hi, pts = r["mean"], r["lo"], r["hi"], np.array([])
            else:
                dr = A.paired_diff(mr[mr["frame"] == kind], a, b, by=("frame_arg",))
                m, lo, hi, pts = dr["mean"].mean(), dr["lo"].min(), dr["hi"].max(), dr["mean"].to_numpy()
            cx.plot([lo, hi], [y + off, y + off], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            cx.plot([m], [y + off], marker=mk, ms=3.6, color=col, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    cx.axvline(0, color=INK2, lw=0.6, zorder=0)
    cx.set_yticks(ys)
    cx.set_yticklabels([c[1] for c in cats])
    cx.set_ylim(-0.6, len(cats) - 0.4)
    cx.set_xlabel("gap in reversed accuracy (pp)")
    cx.set_title("(c) random orthogonal map", loc="left", color=INK)
    _grid(cx)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig2_sweep")


def main():
    e1 = A.load("e1_support_sweep")
    e2 = A.load("e2_rotations")
    geom = A.load("core_geometry")
    fig_curves(e1)
    fig_sweep(e1, e2, geom)
    print("figures written to", ", ".join(str(d) for d in OUT))


if __name__ == "__main__":
    main()
