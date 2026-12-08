"""Generate the LaTeX tables of the revised paper directly from the result CSVs (no hand transcription)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TB = ROOT / "results_rev/tables"
OUT = ROOT / "results_rev/latex_tables"
OUT.mkdir(parents=True, exist_ok=True)
MN = {"rf": "RF", "xgb": "XGB"}
DN = {"unsw": "UNSW-NB15", "cic": "CIC-IDS2017"}


def f(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def pct(x, nd=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{100 * x:+.{nd}f}"


def ci(rel, lo, hi):
    if any(isinstance(v, float) and np.isnan(v) for v in (rel, lo, hi)):
        return "--"
    def g(v):
        v = int(round(100 * v))
        return "0" if v == 0 else f"{v:+d}"
    return f"{g(rel)} [{g(lo)}, {g(hi)}]"


def clean_perf(key):
    for base in (ROOT / "results_submitted/tables", ROOT / "results/tables"):
        p = base / f"{key}_clean_performance.csv"
        if p.exists():
            d = pd.read_csv(p, header=[0, 1], index_col=[0, 1])
            d.index = d.index.set_names(["dataset", "model"])
            return d
    return None


def write(name, s):
    (OUT / name).write_text(s)
    print("wrote", name)


# ------------------------------------------------------------------ Table: clean performance + thresholds
def tab_clean():
    rows = []
    for ds in ("unsw", "cic"):
        cp = clean_perf(ds)
        th = TB / f"{ds}_thresholds.csv"
        th = pd.read_csv(th) if th.exists() else None
        for m in ("rf", "xgb"):
            r = cp.loc[(ds, m)]
            cells = [DN[ds] if m == "rf" else "", MN[m], f(r[("accuracy", "mean")]), f(r[("f1", "mean")]),
                     f(r[("fpr", "mean")]), f(r[("roc_auc", "mean")])]
            for tgt in (0.05, 0.01):
                if th is not None:
                    t = th[(th.model == m) & (np.isclose(th.target_val_fpr, tgt))]
                    cells += [f(t.tau.mean()), f(t.test_fpr.mean()), f(t.test_tpr.mean())]
                else:
                    cells += ["--"] * 3
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Clean test performance at the default threshold $\tau=0.5$ and at operating thresholds selected on out-of-fold training scores for a 5\% or 1\% target false-positive rate (FPR). Means over three seeds (seed SD $\le 0.004$ for every entry). TPR: true-positive rate (recall).}
\label{tab:clean}
\begin{tabular}{@{}llcccccccccc@{}}
\toprule
 & & \multicolumn{4}{c}{$\tau=0.5$} & \multicolumn{3}{c}{5\% target FPR} & \multicolumn{3}{c}{1\% target FPR} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}
Dataset & Model & Acc. & F1 & FPR & ROC-AUC & $\tau$ & Test FPR & Test TPR & $\tau$ & Test FPR & Test TPR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_clean.tex", s)


# ------------------------------------------------------------------ Table: evasion, validity and realised distance
def tab_evasion(ds, label, caption_extra=""):
    e = pd.read_csv(TB / f"{ds}_evasion.csv")
    x = pd.read_csv(TB / f"{ds}_extras.csv")
    eps = sorted(e.eps.unique())
    rows = []
    for m in ("rf", "xgb"):
        for mode, kind, lab in [("unconstrained", "attack", "Unc."), ("constrained", "attack", "Con."),
                                ("constrained", "attack_budget", "Con.\\ (enforced)")]:
            g = e[(e.model == m) & (e["mode"] == mode)].set_index("eps")
            cells = [f"{MN[m]} {lab}"]
            for ep in eps:
                v, sd = g.loc[ep, f"er_{kind}"], g.loc[ep, f"er_{kind}_seed_sd"]
                cells.append(f"{v:.2f} ({sd:.2f})")
            rows.append(" & ".join(cells) + r" \\")
        for mode, lab in [("unconstrained", "Unc."), ("constrained", "Con.")]:
            xx = x[(x.model == m) & (x["mode"] == mode)].set_index("eps")
            rows.append(" & ".join([f"\\quad realised $L_\\infty$, {lab}"] +
                                   [f"{xx.loc[ep, 'linf_mean']:.2f} / {xx.loc[ep, 'linf_med']:.2f}" for ep in eps]) + r" \\")
        g = e[(e.model == m) & (e["mode"] == "constrained")].set_index("eps")
        rows.append(" & ".join(["\\quad realised $L_\\infty$, enforced"] +
                               [f"-- / {g.loc[ep, 'linf_med_attack_budget']:.2f}" for ep in eps]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Evasion rate on """ + DN[ds] + r""" (mean over the three seed-level runs of 300 flows; seed SD in parentheses). Unc.: unconstrained (0\% of outputs satisfy the schema); Con.: constrained (100\%); Con.\ (enforced): constrained with the realised model-feature distance also bounded by $\varepsilon$. Realised $L_\infty$: mean / median over flows of the distance actually realised in the model-feature space (standardised log units). """ + caption_extra + r"""}
\label{""" + label + r"""}
\begin{tabular}{@{}l""" + "c" * len(eps) + r"""@{}}
\toprule
$\varepsilon$ & """ + " & ".join(str(ep) for ep in eps) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write(f"tab_evasion_{ds}.tex", s)


# ------------------------------------------------------------------ Table: controls at one budget
def tab_controls(eps_list=(0.5, 1.0)):
    rows = []
    for ds in ("unsw", "cic"):
        if not (TB / f"{ds}_equal_budget.csv").exists():
            continue
        eb = pd.read_csv(TB / f"{ds}_equal_budget.csv")
        sm = pd.read_csv(TB / f"{ds}_success_matched.csv")
        mt = pd.read_csv(TB / f"{ds}_matched.csv")
        for m in ("rf", "xgb"):
            first = True
            for label, getter in [
                ("Equal budget", lambda e: eb[(eb.model == m) & (eb.eps == e) & (eb.comparison == "constrained") & (eb.metric == "drift_mean")]),
                ("Budget-enforced", lambda e: eb[(eb.model == m) & (eb.eps == e) & (eb.comparison == "budget_enforced") & (eb.metric == "drift_mean")]),
                ("Fixed query (100 it.)", lambda e: eb[(eb.model == m) & (eb.eps == e) & (eb.comparison == "fixed_query") & (eb.metric == "drift_mean")]),
                ("Both evade, same $\\varepsilon$", lambda e: sm[(sm.model == m) & (sm.eps_con == e) & (sm.type == "both_evade_same_eps") & (sm.metric == "drift_mean")]),
            ]:
                cells = [DN[ds] + " " + MN[m] if first else "", label]
                first = False
                for e in eps_list:
                    r = getter(e)
                    if len(r):
                        r = r.iloc[0]
                        cells += [str(int(r.n)), f"{f(r.med_con)} / {f(r.med_unc)}", ci(r.rel, r.rel_lo, r.rel_hi)]
                    else:
                        cells += ["--"] * 3
                rows.append(" & ".join(cells) + r" \\")
            # matched over all budgets (not per eps): span both column groups
            for label, mm, kind, scope, met in [
                ("Realised distance ($\\pm0.10$)", "realised_distance", "attack", "all", "drift_mean"),
                ("\\quad and both evade", "realised_distance", "attack", "both_evade", "drift_mean"),
                ("Output change ($\\pm5\\%$), $\\bar D$", "output_change", "attack", "all", "drift_mean"),
                ("Output change ($\\pm5\\%$), $D_{\\mathrm{exc}}$", "output_change", "attack", "all", "drift_excess"),
            ]:
                r = mt[(mt.model == m) & (mt.match == mm) & (mt.con_kind == kind) & (mt.scope == scope) &
                       (mt.metric == met) & np.isclose(mt.tol, 0.10 if mm == "realised_distance" else 0.05)]
                if len(r):
                    r = r.iloc[0]
                    cells = ["", label, f"{int(r.n)} ({int(r.n_flows)})", f"{f(r.med_con, 4 if met == 'drift_excess' else 3)} / {f(r.med_unc, 4 if met == 'drift_excess' else 3)}",
                             ci(r.rel, r.rel_lo, r.rel_hi), r"\multicolumn{3}{c}{(pooled over all budgets)}"]
                    rows.append(" & ".join(cells) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    hdr = " & ".join([f"\\multicolumn{{3}}{{c}}{{$\\varepsilon={e}$}}" for e in eps_list])
    cm = "".join([f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(eps_list))])
    sub = " & ".join(["$n$ & Median con./unc. & $\\Delta$\\% [95\\% CI]"] * len(eps_list))
    s = r"""\begin{table*}[!t]
\centering
\caption{Constrained vs.\ unconstrained drift under the controls of Section~\ref{sec:method}. Median $\bar D$ over paired outputs (probability units for RF, log-odds for XGB). $\Delta$\%: relative difference of medians, (con.\ $-$ unc.)/unc.; negative values mean less drift under the constrained attack. 95\% CIs from the two-stage cluster bootstrap (seed-level runs, then flows). $n$: paired outputs (for matched rows: pairs, with distinct flows in parentheses). Matching rows pool all budgets and are descriptive, since they condition on attack outcomes. $D_{\mathrm{exc}}$: excess drift, Eq.~\eqref{eq:decomp}.}
\label{tab:controls}
\scriptsize
\begin{tabular}{@{}ll""" + "ccc" * len(eps_list) + r"""@{}}
\toprule
 & & """ + hdr + r""" \\
""" + cm + r"""
Detector & Comparison & """ + sub + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_controls.tex", s)


# ------------------------------------------------------------------ Table: evasion-rate-matched budget pairs
def tab_ermatched():
    rows = []
    for ds in ("unsw", "cic"):
        p = TB / f"{ds}_success_matched.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        t = t[(t.type == "budget_pair_by_er") & (t.metric == "drift_mean")]
        for _, r in t.iterrows():
            flag = "yes" if abs(r.er_gap) <= 0.05 else "no"
            rows.append(" & ".join([DN[ds], MN[r.model], f"{r.eps_con}/{r.eps_unc}", f"{r.er_con:.2f}/{r.er_unc:.2f}",
                                    f"{r.er_gap:+.2f}", flag, str(int(r.n)), f"{f(r.med_con)} / {f(r.med_unc)}",
                                    ci(r.rel, r.rel_lo, r.rel_hi)]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Budget pairs matched by evasion rate: each constrained budget is paired with the unconstrained budget of closest evasion rate, on the same flows. Gap: unc.\ $-$ con.\ evasion rate; pairs with $|\text{gap}|\le0.05$ are treated as matched, larger gaps are shown for completeness. $n$: paired flows (three seed-level runs). Other columns as in Table~\ref{tab:controls}. Descriptive comparison.}
\label{tab:matched}
\scriptsize
\begin{tabular}{@{}llccccccc@{}}
\toprule
Dataset & Model & $\varepsilon_{\mathrm{con}}/\varepsilon_{\mathrm{unc}}$ & Evasion con./unc. & Gap & Matched & $n$ & Median $\bar D$ con./unc. & $\Delta$\% [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_matched.tex", s)


# ------------------------------------------------------------------ Table: CIC summary
def tab_cic():
    e = pd.read_csv(TB / "cic_evasion.csv")
    eb = pd.read_csv(TB / "cic_equal_budget.csv")
    rows = []
    for m in ("rf", "xgb"):
        for ep in (0.1, 0.5, 1.0, 2.0):
            g = e[(e.model == m) & (e.eps == ep)].set_index("mode")
            d = eb[(eb.model == m) & (eb.eps == ep) & (eb.comparison == "constrained")].set_index("metric")
            rows.append(" & ".join([MN[m], str(ep), f"{g.loc['unconstrained', 'er_attack']:.2f}",
                                    f(d.loc['drift_mean', 'med_unc']), f"{d.loc['topk_overlap', 'mean_unc']:.2f}",
                                    f"{g.loc['constrained', 'er_attack']:.2f}", f"{g.loc['constrained', 'er_attack_budget']:.2f}",
                                    f(d.loc['drift_mean', 'med_con']), f"{d.loc['topk_overlap', 'mean_con']:.2f}",
                                    ci(d.loc['drift_mean', 'rel'], d.loc['drift_mean', 'rel_lo'], d.loc['drift_mean', 'rel_hi'])]) + r" \\")
    s = r"""\begin{table*}[!t]
\centering
\caption{CIC-IDS2017 (random split) summary, three seed-level runs of 300 flows. Ev.: evasion rate (mean over runs); Enf.: budget-enforced constrained attack; $\bar D$: median drift over flows; T5: mean top-5 overlap; $\Delta$\%: relative difference of median drift with 95\% cluster-bootstrap CI.}
\label{tab:cic}
\small
\begin{tabular}{@{}llccccccccc@{}}
\toprule
 & & \multicolumn{3}{c}{Unconstrained} & \multicolumn{4}{c}{Constrained} & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
Model & $\varepsilon$ & Ev. & $\bar D$ & T5 & Ev. & Ev.\ (Enf.) & $\bar D$ & T5 & $\Delta$\% [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_cic.tex", s)


# ------------------------------------------------------------------ Table: robustness variants
VNAME = {"unsw": "UNSW-NB15 (main)", "unsw_nocorr": "UNSW-NB15, no corr.\\ filter",
         "unsw_drop_ct_srv_dst": "UNSW-NB15 $-$\\texttt{ct\\_srv\\_dst}", "unsw_drop_dttl": "UNSW-NB15 $-$\\texttt{dttl}",
         "unsw_drop_dmean": "UNSW-NB15 $-$\\texttt{dmean}", "cic": "CIC-IDS2017 (main, random)",
         "cic_nocorr": "CIC-IDS2017, no corr.\\ filter", "cic_drop_dst_port": "CIC-IDS2017 $-$\\texttt{dst\\_port}",
         "cic_drop_bwd_bytes": "CIC-IDS2017 $-$\\texttt{bwd\\_bytes}", "cic_drop_init_win_bwd": "CIC-IDS2017 $-$\\texttt{init\\_win\\_bwd}",
         "cic_temporal": "CIC-IDS2017, temporal split", "cic_lodo_wed": "CIC-IDS2017, LODO Wed.",
         "cic_lodo_thu_am": "CIC-IDS2017, LODO Thu.\\ a.m.",
         "cic_lodo_fri_ddos": "CIC-IDS2017, LODO Fri.\\ DDoS"}


def tab_robust(eps=1.0):
    g = pd.read_csv(TB / "grid_variants.csv")
    rows = []
    order = ["unsw", "unsw_nocorr", "unsw_drop_ct_srv_dst", "unsw_drop_dttl", "unsw_drop_dmean",
             "cic", "cic_nocorr", "cic_drop_dst_port", "cic_drop_bwd_bytes", "cic_drop_init_win_bwd",
             "cic_temporal", "cic_lodo_wed", "cic_lodo_thu_am", "cic_lodo_fri_ddos"]
    for key in order:
        for m in ("rf", "xgb"):
            if key in ("unsw", "cic"):
                eb = pd.read_csv(TB / f"{key}_equal_budget.csv")
                sm = pd.read_csv(TB / f"{key}_success_matched.csv")
                ev = pd.read_csv(TB / f"{key}_evasion.csv")
                r = eb[(eb.model == m) & (eb.eps == eps) & (eb.comparison == "constrained") & (eb.metric == "drift_mean")].iloc[0]
                s2 = sm[(sm.model == m) & (sm.eps_con == eps) & (sm.type == "both_evade_same_eps") & (sm.metric == "drift_mean")]
                e2 = ev[(ev.model == m) & (ev.eps == eps)].set_index("mode")
                vals = dict(n_seeds=3, er_con=e2.loc["constrained", "er_attack"], er_unc=e2.loc["unconstrained", "er_attack"],
                            med_con=r.med_con, med_unc=r.med_unc, rel=r.rel, rel_lo=r.rel_lo, rel_hi=r.rel_hi,
                            both_rel=s2.rel.iloc[0] if len(s2) else np.nan, both_lo=s2.rel_lo.iloc[0] if len(s2) else np.nan,
                            both_hi=s2.rel_hi.iloc[0] if len(s2) else np.nan, n_both=int(s2.n.iloc[0]) if len(s2) else 0)
            else:
                r = g[(g.variant == key) & (g.model == m) & np.isclose(g.eps, eps)]
                if not len(r):
                    continue
                r = r.iloc[0]
                vals = dict(n_seeds=int(r.n_seeds), er_con=r.er_con, er_unc=r.er_unc, med_con=r.med_con, med_unc=r.med_unc,
                            rel=r.rel, rel_lo=r.rel_lo, rel_hi=r.rel_hi, both_rel=r.both_rel, both_lo=r.both_rel_lo,
                            both_hi=r.both_rel_hi, n_both=int(r.n_both))
            rows.append(" & ".join([VNAME[key] if m == "rf" else "", MN[m], str(vals["n_seeds"]),
                                    f"{vals['er_con']:.2f}/{vals['er_unc']:.2f}", f"{f(vals['med_con'])} / {f(vals['med_unc'])}",
                                    ci(vals["rel"], vals["rel_lo"], vals["rel_hi"]), str(vals["n_both"]),
                                    ci(vals["both_rel"], vals["both_lo"], vals["both_hi"])]) + r" \\")
    s = r"""\begin{table*}[!t]
\centering
\caption{Robustness of the paired comparison at $\varepsilon=""" + str(eps) + r"""$ (detectors retrained for every variant). Runs: seed-level runs of 300 flows. Ev.: evasion rate con./unc. $\Delta$\%: relative difference of median drift (con.\ vs.\ unc.) on all paired flows and on flows that evade under both attacks, with 95\% cluster-bootstrap CIs (flow bootstrap when a single run is available). LODO: leave-one-day-out; folds not listed had fewer than 50 detected test attack flows (Section~\ref{sec:robust}).}
\label{tab:robust}
\scriptsize
\begin{tabular}{@{}llcccccc@{}}
\toprule
Variant & Model & Runs & Ev.\ con./unc. & Median $\bar D$ con./unc. & $\Delta$\% all [95\% CI] & $n$ both evade & $\Delta$\% both evade [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_robust.tex", s)


def tab_explainers():
    rows = []
    for ds in ("unsw", "cic"):
        p = TB / f"{ds}_explainers.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        nm = {"treeshap_path": "TreeSHAP (path-dep.)", "treeshap_interventional": "TreeSHAP (interv.)", "kernelshap": "KernelSHAP"}
        for m in ("rf", "xgb"):
            for ex in ("treeshap_path", "treeshap_interventional", "kernelshap"):
                r = t[(t.model == m) & (t.explainer == ex)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append(" & ".join([DN[ds] if (m == "rf" and ex == "treeshap_path") else "",
                                        MN[m] if ex == "treeshap_path" else "", nm[ex], str(int(r.n)),
                                        f"{f(r.med_con)} / {f(r.med_unc)}", ci(r.rel, r.rel_lo, r.rel_hi),
                                        f"{r.top5_con:.2f} / {r.top5_unc:.2f}", str(int(r.n_both)),
                                        f"{f(r.both_med_con)} / {f(r.both_med_unc)}"]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Drift under three SHAP estimators on the same outputs ($\varepsilon=1.0$, first 50 flows of each seed-level run). Path-dependent and interventional TreeSHAP explain the model's raw output (probability for RF, log-odds for XGB); KernelSHAP explains the probability for both models. Columns as in Table~\ref{tab:controls}; T5: mean top-5 overlap.}
\label{tab:explainers}
\scriptsize
\begin{tabular}{@{}lllcccccc@{}}
\toprule
Dataset & Model & Explainer & $n$ & Median $\bar D$ con./unc. & $\Delta$\% [95\% CI] & T5 con./unc. & $n$ both evade & Median $\bar D$ both evade con./unc. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_explainers.tex", s)


def tab_explattack():
    rows = []
    for ds in ("unsw", "cic"):
        p = TB / f"{ds}_explattack.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        nm = {"attack": "Standard constrained", "attack_stealth": "Stealth ($\\min\\bar D$)", "attack_disrupt": "Disrupt ($\\max\\bar D$)"}
        for m in ("rf", "xgb"):
            for k in ("attack", "attack_stealth", "attack_disrupt"):
                r = t[(t.model == m) & (t.kind == k)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rel_ev = r.drift_med_evaded / r.drift_med_base_evaded - 1
                rows.append(" & ".join([DN[ds] if (m == "rf" and k == "attack") else "", MN[m] if k == "attack" else "",
                                        nm[k], f"{r.er:.2f}", f"{r.valid:.2f}", f(r.drift_med_evaded), f"{r.top5_evaded:.2f}",
                                        "--" if k == "attack" else pct(rel_ev),
                                        f(r.drift_med_unc_same_flows) if k == "attack" else ""]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table}[!t]
\centering
\caption{Explanation-targeted constrained attack ($\varepsilon=1.0$, 100 flows per seed-level run, three runs). Only evaded flows are refined, so $\bar D$ (median drift) and T5 (mean top-5 overlap) are computed over the evaded flows. Ev.: evasion rate; Valid: share of schema-satisfying outputs; $\Delta$\%: change of median drift relative to the standard constrained attack on the same evaded flows; Unc.: median drift of the unconstrained attack on all of the same flows.}
\label{tab:explattack}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lllcccccc@{}}
\toprule
Data & Model & Attack & Ev. & Valid & $\bar D$ & T5 & $\Delta$\% & Unc. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_explattack.tex", s)


def tab_thr():
    rows = []
    for ds in ("unsw", "cic"):
        for tag, lab in (("thr05", "5\\%"), ("thr01", "1\\%")):
            p = TB / f"{ds}_{tag}_compare.csv"
            if not p.exists():
                continue
            t = pd.read_csv(p)
            th = pd.read_csv(TB / f"{ds}_thresholds.csv")
            for _, r in t[t.eps.isin([0.5, 1.0, 2.0])].iterrows():
                tau = th[(th.model == r.model) & np.isclose(th.target_val_fpr, 0.05 if tag == "thr05" else 0.01)].tau.mean()
                rows.append(" & ".join([DN[ds], lab, MN[r.model], f"{tau:.3f}", str(r.eps), f"{r.er_con:.2f}/{r.er_unc:.2f}",
                                        f"{f(r.med_con)} / {f(r.med_unc)}", ci(r.rel, r.rel_lo, r.rel_hi), str(int(r.n_both)),
                                        ci(r.both_rel, r.both_rel_lo, r.both_rel_hi)]) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Paired comparison at validation-selected operating thresholds (flows selected and evasion defined at $\tau$; $\tau$ is the mean over seeds). Columns as in Table~\ref{tab:robust}.}
\label{tab:thr}
\scriptsize
\begin{tabular}{@{}llccccccccc@{}}
\toprule
Dataset & Target FPR & Model & $\tau$ & $\varepsilon$ & Ev.\ con./unc. & Median $\bar D$ con./unc. & $\Delta$\% all [95\% CI] & $n$ both evade & $\Delta$\% both evade [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_thr.tex", s)


def tab_family():
    rows = []
    for ds in ("unsw", "cic"):
        p = TB / f"{ds}_per_family_eps1.0.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        for _, r in t.iterrows():
            rows.append(" & ".join([DN[ds], MN[r.model], r.attack_cat, str(int(r.n_flows)), f"{r.er_con:.2f}/{r.er_unc:.2f}",
                                    f"{f(r.drift_med_con)} / {f(r.drift_med_unc)}", str(int(r.n_both_evade)),
                                    f"{f(r.both_med_con)} / {f(r.both_med_unc)}"]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Results by attack family at $\varepsilon=1.0$ (all three seed-level runs pooled). $n$: evaluated flows of the family (randomly sampled among detected attack flows, so the mix follows the detected test distribution). Ev.: evasion rate con./unc.; $\bar D$: median drift.}
\label{tab:family}
\scriptsize
\begin{tabular}{@{}lllccccc@{}}
\toprule
Dataset & Model & Family & $n$ & Ev.\ con./unc. & Median $\bar D$ con./unc. & $n$ both evade & Median $\bar D$ both evade con./unc. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_family.tex", s)


def tab_relaxed():
    p = TB / "unsw_relaxed.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    rows = []
    for _, r in t[t.eps.isin([0.5, 1.0, 2.0])].iterrows():
        rows.append(" & ".join([{"relaxedA": "A", "relaxedB": "B"}[r.variant], MN[r.model], str(r.eps),
                                f"{r.er:.2f} ({r.er_con:.2f}/{r.er_unc:.2f})", f"{r.valid_base_schema:.2f}",
                                f"{f(r.drift_med)} ({f(r.drift_med_con)}/{f(r.drift_med_unc)})"
                                ]) + r" \\")
    s = r"""\begin{table}[!t]
\centering
\caption{Relaxed threat models on UNSW-NB15 (three seed-level runs). A: connection-history counters may also increase; B: additionally, server packets and bytes may increase. In parentheses: the main constrained / unconstrained attack on the same flows. Valid (main): share of outputs that also satisfy the main schema.}
\label{tab:relaxed}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lllccc@{}}
\toprule
TM & Model & $\varepsilon$ & Ev.\ (con./unc.) & Valid (main) & Median $\bar D$ (con./unc.) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("tab_relaxed.tex", s)


def tab_sensitivity():
    rows = []
    for ds in ("unsw", "cic"):
        p = TB / f"{ds}_matched_sensitivity.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        t = t[(t.con_kind == "attack") & (t.scope == "all") & t.metric.isin(["drift_mean", "drift_excess"])]
        for m in ("rf", "xgb"):
            for mm, lab in (("realised_distance", "Realised distance"), ("output_change", "Output change")):
                for tol in sorted(t[t.match == mm].tol.unique()):
                    cells = [DN[ds], MN[m], lab, (f"$\\pm{tol:.2f}$" if mm == "realised_distance" else f"$\\pm{100*tol:.0f}\\%$")]
                    for met in ("drift_mean", "drift_excess"):
                        r = t[(t.model == m) & (t.match == mm) & np.isclose(t.tol, tol) & (t.metric == met)]
                        if len(r):
                            r = r.iloc[0]
                            cells += [f"{int(r.n)}", ci(r.rel, r.rel_lo, r.rel_hi)]
                        else:
                            cells += ["--", "--"]
                    rows.append(" & ".join(cells) + r" \\")
        sm = pd.read_csv(TB / f"{ds}_success_matched.csv")
        sm = sm[(sm.type == "budget_pair_by_er") & (sm.metric == "drift_mean")]
        for m in ("rf", "xgb"):
            g = sm[sm.model == m]
            for tol in (0.02, 0.05, 0.10):
                k = g[g.er_gap.abs() <= tol]
                rels = ", ".join(f"{int(round(100*v)):+d}" for v in k.rel) if len(k) else "none"
                rows.append(" & ".join([DN[ds], MN[m], "Evasion-rate gap", f"$\\le{tol:.2f}$",
                                        str(len(k)) + " pairs", r"\multicolumn{3}{l}{$\Delta$\% of matched pairs: " + rels + "}"]) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    s = r"""\begin{table*}[!t]
\centering
\caption{Sensitivity of the matched comparisons to the matching tolerance (all budgets pooled; $\Delta$\%: relative difference of medians, con.\ vs.\ unc., with 95\% cluster-bootstrap CI). Main analysis: $\pm0.10$, $\pm5\%$ and gap $\le0.05$.}
\label{tab:sensitivity}
\scriptsize
\begin{tabular}{@{}llllcccc@{}}
\toprule
 & & & & \multicolumn{2}{c}{$\bar D$} & \multicolumn{2}{c}{$D_{\mathrm{exc}}$} \\
\cmidrule(lr){5-6}\cmidrule(l){7-8}
Dataset & Model & Matching & Tolerance & $n$ & $\Delta$\% [95\% CI] & $n$ & $\Delta$\% [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_sensitivity.tex", s)


if __name__ == "__main__":
    for fn in (tab_clean, lambda: tab_evasion("unsw", "tab:evasion"),
               lambda: tab_evasion("cic", "tab:evasion_cic"), tab_controls, tab_ermatched, tab_cic, tab_robust,
               tab_explainers, tab_explattack, tab_thr, tab_family, tab_relaxed, tab_sensitivity):
        try:
            fn()
        except Exception as ex:  # keep going while results are still arriving
            print("skip", getattr(fn, "__name__", "lambda"), type(ex).__name__, ex)
