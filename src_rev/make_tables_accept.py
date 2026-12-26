"""LaTeX tables for the post-acceptance revision, generated from results_rev/tables_accept."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TA = ROOT / "results_rev/tables_accept"
TB = ROOT / "results_rev/tables"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_rev/latex_accept"
OUT.mkdir(parents=True, exist_ok=True)
EPS = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
ev = pd.read_csv(TA / "evasion_ci.csv")
env = pd.read_csv(TA / "budget_envelope.csv")


def cell(r):
    return f"{r.er:.2f} [{r.er_lo:.2f}, {r.er_hi:.2f}]"


def evasion_table(ds, label, dsname, old_tex):
    """Replace the evasion rows of the accepted table by mean [95% CI]; keep the realised-distance rows."""
    lines = Path(old_tex).read_text().splitlines()
    out = []
    lab_map = {"Unc.": ("attack", "unconstrained"), "Con.": ("attack", "constrained"),
               "Con.\\ (enforced)": ("attack_budget", "constrained")}
    for ln in lines:
        st = ln.strip()
        hit = None
        for mname, model in (("RF", "rf"), ("XGB", "xgb")):
            for lab, (kind, mode) in lab_map.items():
                if st.startswith(f"{mname} {lab} &"):
                    hit = (model, kind, mode, mname, lab)
        if st.startswith("\\caption{"):
            ln = ("\\caption{Evasion rate on " + dsname + " (mean over the 900 flows of the three seed-level runs; "
                  "brackets: 95\\% two-stage cluster-bootstrap confidence interval (CI), resampling seed-level runs "
                  "and then flows). Unc.: unconstrained (0\\% of outputs satisfy the schema); Con.: constrained "
                  "(100\\%); Con.\\ (enforced): constrained with the realised model-feature distance also bounded by "
                  "$\\varepsilon$. Best over budgets $\\le\\varepsilon$: share of flows for which the budget-enforced "
                  "attack found an evading point at some budget up to $\\varepsilon$; the budget-enforced sets are "
                  "nested, so these points are also feasible at $\\varepsilon$ and the value is a lower bound on the "
                  "evasion reachable at $\\varepsilon$. Realised $L_\\infty$: mean / median over flows of the distance "
                  "actually realised in the model-feature space (standardised log units).}")
        if st.startswith("\\begin{tabular}"):
            out.append("\\footnotesize")
        if hit:
            model, kind, mode, mname, lab = hit
            cells = [cell(ev[(ev.dataset == ds) & (ev.model == model) & (ev["mode"] == mode) &
                             (ev.kind == kind) & (ev.eps == e)].iloc[0]) for e in EPS]
            out.append(f"{mname} {lab} & " + " & ".join(cells) + r" \\")
            if kind == "attack_budget":
                e2 = env[(env.dataset == ds) & (env.model == model)].set_index("eps")
                out.append("\\quad enforced, best over budgets $\\le\\varepsilon$ & " +
                           " & ".join(f"{e2.loc[e, 'er_envelope']:.2f}" for e in EPS) + r" \\")
            continue
        out.append(ln)
    return "\n".join(out) + "\n"


def fixedq_table():
    f = pd.read_csv(TA / "fixedq_vs_best100.csv")
    rows = []
    for ds, dname in (("unsw", "UNSW-NB15"), ("cic", "CIC-IDS2017")):
        for model, mname in (("rf", "RF"), ("xgb", "XGB")):
            for mode, mo in (("constrained", "Con."), ("unconstrained", "Unc.")):
                for e in (0.5, 1.0, 2.0):
                    r = f[(f.dataset == ds) & (f.model == model) & (f["mode"] == mode) & (f.eps == e)].iloc[0]
                    md = 3 if model == "rf" else 2
                    rows.append(f"{dname} & {mname} & {mo} & {e} & {r.ev_search:.2f} / {r.ev_random:.2f} & "
                                f"{r.med_search:.{md}f} / {r.med_random:.{md}f} & "
                                f"{100*r.rel:+.0f} [{100*r.rel_lo:+.0f}, {100*r.rel_hi:+.0f}] & {int(r.n_both)} & "
                                f"{100*r.rel_both:+.0f} [{100*r.rel_both_lo:+.0f}, {100*r.rel_both_hi:+.0f}] \\\\")
            rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    cap = ("Fixed-query search vs.\\ the query-matched random baseline: both use all 100 queries per flow and "
           "neither stops at evasion. Ev.: evasion rate search / random; median $\\bar D$ search / random "
           "(probability units for RF, log-odds for XGB); $\\Delta$\\%: relative difference of medians, "
           "(search $-$ random)/random, with 95\\% cluster-bootstrap CI, on all 900 paired flows and on the flows "
           "that evade under both ($n$). Positive values mean more drift under the adversarial search.")
    return ("\\begin{table*}[!t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:fixedq}\n\\footnotesize\n"
            "\\begin{tabular}{@{}lllcccccc@{}}\n\\toprule\nDataset & Model & Mode & $\\varepsilon$ & Ev.\\ search/random & "
            "Median $\\bar D$ search/random & $\\Delta$\\% all [95\\% CI] & $n$ both evade & $\\Delta$\\% both evade [95\\% CI] \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n\\end{table*}\n")


def nosttl_table():
    s = pd.read_csv(TA / "nosttl_summary.csv")
    p = pd.read_csv(TA / "nosttl_paired.csv")
    rows = []
    for model, mname in (("rf", "RF"), ("xgb", "XGB")):
        for e in (0.25, 0.5, 1.0, 2.0):
            c = s[(s.model == model) & (s["mode"] == "constrained") & (s.eps == e)].iloc[0]
            u = s[(s.model == model) & (s["mode"] == "unconstrained") & (s.eps == e)].iloc[0]
            q = p[(p.model == model) & (p.eps == e)].iloc[0]
            md = 3 if model == "rf" else 2
            rows.append(f"{mname} & {e} & {c.ev:.2f} / {u.ev:.2f} & {c.med_drift:.{md}f} / {u.med_drift:.{md}f} & "
                        f"{q.ratio:.2f} [{q.lo:.2f}, {q.hi:.2f}] & {c.top5:.2f} / {u.top5:.2f} & "
                        f"{c.rank_med:.2f} / {u.rank_med:.2f} & {c.reach_med:.2f} / {u.reach_med:.2f} & "
                        f"{c.fixed_med:.{md}f} / {u.fixed_med:.{md}f} \\\\")
        rows.append(r"\midrule" if model == "rf" else r"\bottomrule")
    cap = ("UNSW-NB15 with source TTL removed from the model input (detectors retrained, three seeds, 900 flows "
           "per cell). Values are constrained / unconstrained. Ev.: evasion rate; $\\bar D$: median drift; ratio: "
           "seed-adjusted geometric-mean ratio of constrained to unconstrained drift from the mixed model of "
           "Section~\\ref{sec:stats} with 95\\% CI; T5: mean top-5 overlap; $\\rho$: median rank correlation; "
           "reach: median reachable-drift share (uniform spread: 0.50); fixed: median drift on fixed features.")
    return ("\\begin{table*}[!t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:nosttl}\n\\footnotesize\n"
            "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\nModel & $\\varepsilon$ & Ev. & Median $\\bar D$ & Ratio [95\\% CI] & "
            "T5 & $\\rho$ & Reach & Fixed \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n\\end{table*}\n")


SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
(OUT / "tab_evasion_unsw.tex").write_text(evasion_table("unsw", "tab:evasion", "UNSW-NB15", SRC / "tab_evasion_unsw.tex"))
(OUT / "tab_evasion_cic.tex").write_text(evasion_table("cic", "tab:evasion_cic", "CIC-IDS2017", SRC / "tab_evasion_cic.tex"))
(OUT / "tab_fixedq.tex").write_text(fixedq_table())
(OUT / "tab_nosttl.tex").write_text(nosttl_table())
print("written to", OUT)
