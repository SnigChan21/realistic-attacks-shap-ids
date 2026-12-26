"""Post-acceptance analyses, part 2 (from the saved per-flow records; no new attacks).

1. Envelope evasion of the budget-enforced attack: the budget-enforced sets are nested
   (S_enf(eps1) is a subset of S_enf(eps2) for eps1 < eps2), so a flow that evades at any budget
   <= eps has a feasible evading point at eps. The share of such flows is a lower bound on the
   evasion that a search warm-started from smaller budgets would reach at eps.
2. Fixed-query search vs the query-matched random baseline (both use all 100 queries).
3. Seed-aware mixed-model p-values for top-5 overlap, rank correlation and reachable-drift share
   (paired differences, random intercept per trained detector, t test with detectors-1 df).
4. UNSW-NB15 without source TTL: all metrics, including rank correlation and fixed-feature drift.
"""
import numpy as np
import pandas as pd

import analyze_rev as A
from stats_accept import OUT, mixed_paired, _tp
import statsmodels.formula.api as smf
from scipy.stats import t as tdist

ROOT = A.ROOT


def envelope():
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        b = core[core.kind == "attack_budget"].sort_values("eps")
        for model, g in b.groupby("model"):
            piv = g.pivot_table(index=["seed", "flow"], columns="eps", values="evaded", aggfunc="max")
            piv = piv.astype(float)
            env = piv.cummax(axis=1)
            for e in piv.columns:
                tmp = env[e].reset_index().rename(columns={e: "env"})
                m, lo, hi = A.boot_rate(tmp, "env", rng_seed=2)
                rows.append(dict(dataset=ds, model=model, eps=e, er_enforced=piv[e].mean(),
                                 er_envelope=m, env_lo=lo, env_hi=hi, n=len(tmp)))
    pd.DataFrame(rows).to_csv(OUT / "budget_envelope.csv", index=False)


def fixedq_vs_best100():
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        for model in ("rf", "xgb"):
            for mode in ("constrained", "unconstrained"):
                for eps in (0.5, 1.0, 2.0):
                    p = A.pair(core[core.model == model], "attack_fixedq", mode, "noise_best100", mode,
                               eps, eps, cols=("drift_mean",))
                    if p.empty:
                        continue
                    d, lo, hi, rel, rlo, rhi = A.cluster_boot(p, "drift_mean_a", "drift_mean_b", rng_seed=7)
                    both = p[p.evaded_a & p.evaded_b]
                    if len(both) >= 10:
                        _, _, _, rb, rblo, rbhi = A.cluster_boot(both, "drift_mean_a", "drift_mean_b", rng_seed=8)
                    else:
                        rb = rblo = rbhi = np.nan
                    rows.append(dict(dataset=ds, model=model, mode=mode, eps=eps, n=len(p),
                                     ev_search=p.evaded_a.mean(), ev_random=p.evaded_b.mean(),
                                     med_search=p.drift_mean_a.median(), med_random=p.drift_mean_b.median(),
                                     rel=rel, rel_lo=rlo, rel_hi=rhi, n_both=len(both),
                                     rel_both=rb, rel_both_lo=rblo, rel_both_hi=rbhi))
    pd.DataFrame(rows).to_csv(OUT / "fixedq_vs_best100.csv", index=False)


def mixed_diff(df, a, b):
    d = pd.DataFrame({"y": np.asarray(df[a], float) - np.asarray(df[b], float), "seed": df["seed"].to_numpy()})
    d = d[np.isfinite(d.y)]
    k = d.seed.nunique()
    if len(d) < 10 or k < 2 or d.y.std() == 0:
        return np.nan, np.nan
    try:
        m = smf.mixedlm("y ~ 1", d, groups=d["seed"]).fit(reml=True, method="powell")
        return m.params["Intercept"], _tp(m.params["Intercept"], m.bse["Intercept"], k)
    except Exception:
        return np.nan, np.nan


def bounded_metrics_mixed():
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        for model in ("rf", "xgb"):
            for eps in A.EPS_ALL:
                p = A.pair(core[core.model == model], "attack", "constrained", "attack", "unconstrained",
                           eps, eps, cols=("topk_overlap", "spearman", "reach_share"))
                for met in ("topk_overlap", "spearman", "reach_share"):
                    est, pm = mixed_diff(p, f"{met}_a", f"{met}_b")
                    rows.append(dict(dataset=ds, model=model, eps=eps, metric=met, n=len(p),
                                     mean_con=p[f"{met}_a"].mean(), mean_unc=p[f"{met}_b"].mean(),
                                     med_con=p[f"{met}_a"].median(), med_unc=p[f"{met}_b"].median(),
                                     mixed_diff=est, p_mixed=pm,
                                     seeds_con_gt_unc=int((p.groupby("seed")[f"{met}_a"].mean()
                                                           > p.groupby("seed")[f"{met}_b"].mean()).sum())))
    out = pd.DataFrame(rows)
    for (ds, met), idx in out.groupby(["dataset", "metric"]).groups.items():
        out.loc[idx, "p_mixed_holm"] = A.holm(out.loc[idx, "p_mixed"].to_numpy())
    out.to_csv(OUT / "bounded_metrics_mixed.csv", index=False)


def nosttl():
    d = pd.read_csv(ROOT / "results/tables/unsw_nosttl_all_seeds_per_flow_results.csv.gz")
    d = d[d.kind == "attack"]
    rows = []
    for (model, mode, eps), g in d.groupby(["model", "mode", "eps"]):
        rows.append(dict(model=model, mode=mode, eps=eps, n=len(g), ev=g.evaded.mean(),
                         med_drift=g.drift_mean.median(), top5=g.topk_overlap.mean(),
                         rank_med=g.spearman.median(), reach_med=g.reach_share.median(),
                         fixed_med=g.fixed_drift_mean.median(), n_seeds=g.seed.nunique()))
    out = pd.DataFrame(rows)
    # paired con vs unc drift with seed-aware test
    prs = []
    for (model, eps), g in d.groupby(["model", "eps"]):
        a = g[g["mode"] == "constrained"]; b = g[g["mode"] == "unconstrained"]
        p = a.merge(b, on=["model", "seed", "flow"], suffixes=("_a", "_b"))
        r, lo, hi, pm = mixed_paired(p, "drift_mean_a", "drift_mean_b")
        prs.append(dict(model=model, eps=eps, n=len(p), ratio=r, lo=lo, hi=hi, p_mixed=pm))
    out.to_csv(OUT / "nosttl_summary.csv", index=False)
    pd.DataFrame(prs).to_csv(OUT / "nosttl_paired.csv", index=False)


if __name__ == "__main__":
    envelope(); print("envelope", flush=True)
    fixedq_vs_best100(); print("fixedq", flush=True)
    bounded_metrics_mixed(); print("bounded", flush=True)
    nosttl(); print("nosttl", flush=True)
