"""Post-acceptance statistics (IEEE Access minor revision).

1. Evasion-rate 95% CIs for every search variant (two-stage cluster bootstrap: seed-level runs,
   then flows within run), for Tables 4 and 13.
2. Seed-aware p-values. The 900 flows of a cell share three trained detectors, so flows are not
   independent. For each paired comparison we fit a linear mixed model to the per-flow difference
   (a - b) with a random intercept for the trained detector (seed); the fixed intercept is the
   seed-adjusted mean difference. For unpaired comparisons (evaded vs not evaded) the model is
   drift ~ group + (1 | seed). Reported next to the pooled Wilcoxon / Mann-Whitney p-values.
3. Equivalence (TOST-style) check for comparisons described as "similar": the 90% cluster-bootstrap
   interval of the relative difference of medians must lie inside +/- margin.

Usage: python3 stats_accept.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import analyze_rev as A

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_rev/tables_accept"
OUT.mkdir(parents=True, exist_ok=True)
KINDS = ["attack", "attack_fixedq", "attack_budget", "noise_best100", "noise"]


def _offset(*arrs):
    v = np.concatenate([np.asarray(a, float) for a in arrs])
    v = v[np.isfinite(v)]
    return 0.01 * np.median(v) if np.median(v) > 0 else 1e-6


def _tp(est, se, k):
    """Two-sided p from a t distribution with k-1 df (k = number of trained detectors)."""
    from scipy.stats import t
    return float(2 * t.sf(abs(est / se), df=max(k - 1, 1)))


def mixed_paired(df, a, b):
    """Linear mixed model on the per-flow log ratio log((a+c)/(b+c)) with a random intercept for
    the trained detector (seed), REML, Powell optimiser. Returns the seed-adjusted geometric-mean
    ratio exp(beta), its 95% CI and a p-value from a t test with (detectors - 1) df."""
    from scipy.stats import t
    c = _offset(df[a], df[b])
    d = pd.DataFrame({"y": np.log((np.asarray(df[a], float) + c) / (np.asarray(df[b], float) + c)),
                      "seed": df["seed"].to_numpy()})
    d = d[np.isfinite(d.y)]
    k = d.seed.nunique()
    if len(d) < 10 or k < 2:
        return np.nan, np.nan, np.nan, np.nan
    try:
        m = smf.mixedlm("y ~ 1", d, groups=d["seed"]).fit(reml=True, method="powell")
        est, se = m.params["Intercept"], m.bse["Intercept"]
        q = t.ppf(0.975, max(k - 1, 1))
        return np.exp(est), np.exp(est - q * se), np.exp(est + q * se), _tp(est, se, k)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def mixed_unpaired(df, col, group_col):
    """log(drift + c) ~ group + (1 + group | seed); t test on (detectors - 1) df.
    Returns the seed-adjusted ratio exp(beta) (evaded / not evaded) and p."""
    c = _offset(df[col])
    d = pd.DataFrame({"y": np.log(np.asarray(df[col], float) + c),
                      "g": df[group_col].astype(int).to_numpy(), "seed": df["seed"].to_numpy()})
    k = d.seed.nunique()
    if d.g.nunique() < 2 or k < 2:
        return np.nan, np.nan
    for re in ("~g", None):
        try:
            m = smf.mixedlm("y ~ g", d, groups=d["seed"], re_formula=re).fit(reml=True, method="powell")
            if np.isfinite(m.bse["g"]):
                return np.exp(m.params["g"]), _tp(m.params["g"], m.bse["g"], k)
        except Exception:
            continue
    return np.nan, np.nan


def evasion_cis():
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        for (model, mode, eps, kind), g in core.groupby(["model", "mode", "eps", "kind"]):
            if kind not in KINDS:
                continue
            g = g.assign(ev=g.evaded.astype(float))
            m, lo, hi = A.boot_rate(g, "ev", rng_seed=1)
            seed_rates = g.groupby("seed").ev.mean()
            rows.append(dict(dataset=ds, model=model, mode=mode, eps=eps, kind=kind, er=m,
                             er_lo=lo, er_hi=hi, n_flows=len(g), n_seeds=g.seed.nunique(),
                             seed_min=seed_rates.min(), seed_max=seed_rates.max()))
        print("evasion CIs", ds, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "evasion_ci.csv", index=False)


def equal_budget_mixed():
    """Constrained vs unconstrained, same flows, same eps (the comparison behind Tables 5-6)."""
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        for model in ("rf", "xgb"):
            for eps in A.EPS_ALL:
                for kind_c in ("attack", "attack_budget", "attack_fixedq"):
                    p = A.pair(core[core.model == model], kind_c, "constrained", "attack",
                               "unconstrained", eps, eps,
                               cols=("drift_mean", "drift_excess", "reach_share", "fixed_drift_mean"))
                    if p.empty:
                        continue
                    for met in ("drift_mean", "drift_excess", "reach_share"):
                        est, lo, hi, pm = mixed_paired(p, f"{met}_a", f"{met}_b")
                        pw, r = A.paired_test(p[f"{met}_a"], p[f"{met}_b"])
                        seeds_lt = int((p.groupby("seed")[f"{met}_a"].median()
                                        < p.groupby("seed")[f"{met}_b"].median()).sum())
                        rows.append(dict(dataset=ds, model=model, eps=eps, kind_con=kind_c,
                                         metric=met, n=len(p), mixed_ratio=est, mixed_lo=lo,
                                         mixed_hi=hi, p_mixed=pm, p_wilcoxon_pooled=pw,
                                         seeds_con_lt_unc=seeds_lt, n_seeds=p.seed.nunique()))
        print("equal budget", ds, flush=True)
    out = pd.DataFrame(rows)
    for (ds, kc, met), idx in out.groupby(["dataset", "kind_con", "metric"]).groups.items():
        out.loc[idx, "p_mixed_holm"] = A.holm(out.loc[idx, "p_mixed"].to_numpy())
    out.to_csv(OUT / "equal_budget_mixed.csv", index=False)


def success_matched_mixed_and_equivalence(margins=(0.10, 0.20)):
    """Flows that evade under both modes: drift compared on the same flows; TOST-style check."""
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        for model in ("rf", "xgb"):
            for eps in A.EPS_ALL:
                p = A.pair(core[core.model == model], "attack", "constrained", "attack",
                           "unconstrained", eps, eps, cols=("drift_mean",))
                p = p[p.evaded_a & p.evaded_b]
                if len(p) < 10:
                    continue
                est, lo, hi, pm = mixed_paired(p, "drift_mean_a", "drift_mean_b")
                # 90% two-stage bootstrap CI of the relative difference of medians
                rel90 = boot_rel_ci(p, "drift_mean_a", "drift_mean_b", level=0.90)
                row = dict(dataset=ds, model=model, eps=eps, n=len(p), mixed_ratio=est,
                           p_mixed=pm, rel=rel90[0], rel90_lo=rel90[1], rel90_hi=rel90[2])
                for mg in margins:
                    row[f"equiv_{int(mg*100)}"] = bool(rel90[1] > -mg and rel90[2] < mg)
                rows.append(row)
        print("success matched", ds, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "success_matched_equivalence.csv", index=False)


def boot_rel_ci(df, a, b, level=0.90, rng_seed=5):
    rng = np.random.default_rng(rng_seed)
    groups = [g[[a, b]].to_numpy(float) for _, g in df.groupby("seed")]
    k = len(groups)
    allv = np.vstack(groups)
    r0 = (np.median(allv[:, 0]) - np.median(allv[:, 1])) / np.median(allv[:, 1])
    rs = np.empty(A.B)
    for i in range(A.B):
        v = np.vstack([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))]
                       for j in rng.integers(0, k, k)])
        rs[i] = (np.median(v[:, 0]) - np.median(v[:, 1])) / np.median(v[:, 1])
    q = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(rs, [q, 100 - q])
    return r0, lo, hi


def extras_mixed():
    """Evaded vs non-evaded flows within a mode (the unpaired comparison)."""
    rows = []
    for ds in ("unsw", "cic"):
        core = A.load(f"core_{ds}")
        a = core[core.kind == "attack"]
        for (model, mode, eps), g in a.groupby(["model", "mode", "eps"]):
            est, pm = mixed_unpaired(g, "drift_mean", "evaded")
            pw, r = A.unpaired_test(g[g.evaded].drift_mean, g[~g.evaded].drift_mean)
            rows.append(dict(dataset=ds, model=model, mode=mode, eps=eps,
                             mixed_ratio_evaded_vs_not=est, p_mixed=pm, p_mwu_pooled=pw))
        print("extras", ds, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "extras_mixed.csv", index=False)


if __name__ == "__main__":
    evasion_cis()
    equal_budget_mixed()
    success_matched_mixed_and_equivalence()
    extras_mixed()
