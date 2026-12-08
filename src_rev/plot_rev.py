"""Figures for the revised paper (same palette as src/plot_colour.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CK, TB, F = ROOT / "results_rev/chunks", ROOT / "results_rev/tables", ROOT / "results_rev/figures"
F.mkdir(parents=True, exist_ok=True)
MNAME = {"rf": "Random Forest", "xgb": "XGBoost"}
DNAME = {"unsw": "UNSW-NB15", "cic": "CIC-IDS2017"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "figure.dpi": 200,
                     "savefig.bbox": "tight", "axes.edgecolor": "#555555"})
COL = {"unconstrained": "#D4895A", "constrained": "#5B86B4", "budget": "#3E7D5A", "noise": "#888888"}


def load(prefix):
    fs = [f for f in sorted(CK.glob(f"{prefix}*.parquet")) if "SKIPPED" not in f.name]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def seed_band(g, col, agg="median"):
    s = g.groupby(["eps", "seed"])[col].agg(agg).groupby("eps")
    return s.mean(), s.min(), s.max()


def fig_drift(ds, core):
    """Median drift vs budget: unconstrained, constrained, budget-enforced, noise (single and best-of-100)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, m in zip(axes, ["rf", "xgb"]):
        c = core[core.model == m]
        lines = [("unconstrained", "attack", "unconstrained", "-", "o"),
                 ("constrained", "attack", "constrained", "-", "s"),
                 ("constrained", "attack_budget", "budget", "-", "^"),
                 ("unconstrained", "noise_best100", "unconstrained", ":", "o"),
                 ("constrained", "noise_best100", "constrained", ":", "s")]
        labels = {"attack": "attack", "attack_budget": "budget-enforced attack", "noise_best100": "best-of-100 noise"}
        for mode, kind, colk, ls, mk in lines:
            g = c[(c["mode"] == mode) & (c.kind == kind)]
            if g.empty:
                continue
            mid, lo, hi = seed_band(g, "drift_mean")
            ax.plot(mid.index, mid, ls=ls, marker=mk, ms=3, lw=1.1, color=COL[colk],
                    mfc=COL[colk] if ls == "-" else "white",
                    label=f"{mode if kind != 'attack_budget' else 'constrained'}: {labels[kind]}")
            ax.fill_between(mid.index, lo, hi, color=COL[colk], alpha=0.15, lw=0)
        ax.set_title(MNAME[m])
        ax.set_xlabel(r"budget $\varepsilon$ (standardised log space, $L_\infty$)")
        ax.set_ylabel("median drift $\\bar D$ " + ("(probability)" if m == "rf" else "(log-odds)"))
        ax.grid(alpha=0.35, lw=0.4)
    axes[1].legend(fontsize=5.8, frameon=False)
    fig.savefig(F / f"{ds}_fig_drift_vs_eps.pdf")
    plt.close(fig)


def fig_evasion(ds, core):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, m in zip(axes, ["rf", "xgb"]):
        c = core[core.model == m]
        for mode, kind, colk, mk, lab in [("unconstrained", "attack", "unconstrained", "o", "unconstrained"),
                                          ("constrained", "attack", "constrained", "s", "constrained"),
                                          ("constrained", "attack_budget", "budget", "^", "budget-enforced")]:
            g = c[(c["mode"] == mode) & (c.kind == kind)]
            if g.empty:
                continue
            mid, lo, hi = seed_band(g, "evaded", "mean")
            ax.plot(mid.index, mid, marker=mk, ms=3, lw=1.1, color=COL[colk], label=f"{lab}: evasion rate")
            ax.fill_between(mid.index, lo, hi, color=COL[colk], alpha=0.15, lw=0)
            t5, _, _ = seed_band(g, "topk_overlap", "mean")
            ax.plot(t5.index, t5, marker=mk, ms=3, lw=1.0, ls=":", mfc="white", color=COL[colk],
                    label=f"{lab}: top-5 overlap")
        ax.set_ylim(0, 1.05)
        ax.set_title(MNAME[m])
        ax.set_xlabel(r"budget $\varepsilon$")
        ax.set_ylabel("rate (mean over flows)")
        ax.grid(alpha=0.35, lw=0.4)
    axes[1].legend(fontsize=5.6, frameon=False, ncol=1)
    fig.savefig(F / f"{ds}_fig_evasion_top5.pdf")
    plt.close(fig)


def fig_decomp(ds, core):
    """Output-implied vs excess drift at each budget (means over flows, so the stacks add up to mean drift)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    a = core[core.kind == "attack"]
    for ax, m in zip(axes, ["rf", "xgb"]):
        eps = sorted(a.eps.unique())
        w = 0.38
        for j, mode in enumerate(["unconstrained", "constrained"]):
            g = a[(a.model == m) & (a["mode"] == mode)].groupby("eps")
            net, exc = g.drift_net.mean(), g.drift_excess.mean()
            x = np.arange(len(eps)) + (j - 0.5) * w
            ax.bar(x, net.reindex(eps), w, color=COL[mode], alpha=0.55, label=f"{mode}: $D_{{out}}$")
            ax.bar(x, exc.reindex(eps), w, bottom=net.reindex(eps), color=COL[mode], hatch="////",
                   edgecolor="white", lw=0, label=f"{mode}: $D_{{exc}}$")
        ax.set_xticks(np.arange(len(eps)), [str(e) for e in eps])
        ax.set_xlabel(r"budget $\varepsilon$")
        ax.set_ylabel("mean drift component " + ("(prob.)" if m == "rf" else "(log-odds)"))
        ax.set_title(MNAME[m])
        ax.grid(alpha=0.35, lw=0.4, axis="y")
    axes[0].legend(fontsize=5.8, frameon=False)
    fig.savefig(F / f"{ds}_fig_decomposition.pdf")
    plt.close(fig)


def fig_convergence(ds):
    f = TB / f"{ds}_convergence.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, m in zip(axes, ["rf", "xgb"]):
        for mode in ["unconstrained", "constrained"]:
            for eps, ls in [(0.5, ":"), (1.0, "-"), (2.0, "--")]:
                g = t[(t.model == m) & (t["mode"] == mode) & (t.eps == eps) & (t.search == "stop_at_success")]
                if len(g):
                    ax.plot(g.iter, g.evasion, ls=ls, color=COL[mode], lw=1.0, label=f"{mode}, $\\varepsilon$={eps}")
        ax.set_title(MNAME[m])
        ax.set_xlabel("iteration (queries per flow)")
        ax.set_ylabel("evasion rate")
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.35, lw=0.4)
    axes[1].legend(fontsize=5.6, frameon=False)
    fig.savefig(F / f"{ds}_fig_convergence.pdf")
    plt.close(fig)


def fig_reach(ds, core, eps=1.0):
    a = core[(core.kind == "attack") & (core.eps == eps)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    data, labels, cols = [], [], []
    for m in ["rf", "xgb"]:
        for mode in ["unconstrained", "constrained"]:
            data.append(a[(a.model == m) & (a["mode"] == mode)].reach_share.dropna())
            labels.append(f"{'RF' if m == 'rf' else 'XGB'}\n{mode[:5]}.")
            cols.append(COL[mode])
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c)
        p.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6.5)
    ax.set_ylabel("reachable-drift share")
    ax.grid(alpha=0.35, lw=0.4, axis="y")
    fig.savefig(F / f"{ds}_fig_reach_share.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["unsw", "cic"]):
        core = load(f"core_{ds}_")
        if core.empty:
            continue
        fig_drift(ds, core)
        fig_evasion(ds, core)
        fig_decomp(ds, core)
        fig_convergence(ds)
        fig_reach(ds, core)
        print("figures", ds)
