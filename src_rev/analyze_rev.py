"""Analysis for the revision: every table and number in the revised paper comes from here.

Usage: python3 analyze_rev.py [unsw|cic|all]
Reads results_rev/chunks/*.parquet, writes results_rev/tables/*.csv and results_rev/numbers.json.

Statistics
* Paired comparisons (constrained vs unconstrained on the same flows): Wilcoxon signed-rank,
  rank-biserial r, Holm correction within each table.
* Uncertainty: two-stage cluster bootstrap (seeds, then flows within seed), 2,000 replicates,
  95% percentile CI for the difference of medians and for the relative difference.
* Matching: explicit tolerances (realised distance, evasion-rate gap, output change); flows are
  paired within (seed, model, flow), so the same flow is compared with itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "results_rev/chunks"
TB = ROOT / "results_rev/tables"
TB.mkdir(parents=True, exist_ok=True)
import os
B = int(os.environ.get("NBOOT", 2000))
EPS_ALL = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
NUM = {}


def load(prefix):
    fs = sorted(CK.glob(f"{prefix}*.parquet"))
    fs = [f for f in fs if "SKIPPED" not in f.name]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


# ------------------------------------------------------------------ statistics helpers
def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out


def paired_test(a, b):
    """Wilcoxon signed-rank on a-b; rank-biserial r (positive: a > b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d = d[d != 0]
    if len(d) < 6:
        return np.nan, np.nan
    _, p = wilcoxon(a, b, zero_method="wilcox")
    rk = pd.Series(np.abs(d)).rank().to_numpy()
    r = (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()
    return p, r


def unpaired_test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return p, 2 * u / (len(a) * len(b)) - 1


def cluster_boot(df, col_a, col_b, rng_seed=0, stat=np.median):
    """Two-stage bootstrap: resample seed-level runs (clusters), then flows within each run; all rows
    of a resampled flow are kept together (a flow can contribute several matched pairs).
    Returns (diff, lo, hi, rel, rel_lo, rel_hi) with diff = stat(a) - stat(b), rel = diff / stat(b)."""
    rng = np.random.default_rng(rng_seed)
    fl = df["flow"] if "flow" in df else pd.Series(np.arange(len(df)), index=df.index)
    groups = []
    for sd, g in df.assign(_f=fl.values).groupby("seed"):
        v = g[[col_a, col_b]].to_numpy(float)
        codes, uniq = pd.factorize(g["_f"])
        order = np.argsort(codes, kind="stable")
        bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
        groups.append((v[order], bounds))
    if not groups:
        return (np.nan,) * 6
    allv = np.vstack([g[0] for g in groups])
    sb0 = stat(allv[:, 1])
    d0 = stat(allv[:, 0]) - sb0
    r0 = d0 / sb0 if sb0 != 0 else np.nan
    ds, rs = np.empty(B), np.empty(B)
    k = len(groups)
    for i in range(B):
        parts = []
        for j in rng.integers(0, k, k):
            v, bnd = groups[j]
            nf = len(bnd) - 1
            pick = rng.integers(0, nf, nf)
            if nf == len(v):           # one row per flow: fast path
                parts.append(v[pick])
            else:
                idx = np.concatenate([np.arange(bnd[f], bnd[f + 1]) for f in pick])
                parts.append(v[idx])
        v = np.vstack(parts)
        sb = stat(v[:, 1])
        ds[i] = stat(v[:, 0]) - sb
        rs[i] = ds[i] / sb if sb != 0 else np.nan
    lo, hi = np.nanpercentile(ds, [2.5, 97.5])
    rlo, rhi = np.nanpercentile(rs, [2.5, 97.5])
    return d0, lo, hi, r0, rlo, rhi


def boot_rate(df, col, rng_seed=0):
    """Cluster-bootstrap CI for a mean (e.g. evasion rate)."""
    rng = np.random.default_rng(rng_seed)
    groups = [g[col].to_numpy(float) for _, g in df.groupby("seed")]
    k = len(groups)
    m = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, k, k)
        m[i] = np.concatenate([groups[j][rng.integers(0, len(groups[j]), len(groups[j]))] for j in pick]).mean()
    lo, hi = np.percentile(m, [2.5, 97.5])
    return np.concatenate(groups).mean(), lo, hi


def pair(df, kind_a, mode_a, kind_b, mode_b, eps_a=None, eps_b=None, cols=("drift_mean",)):
    """Pair rows of the same (model, seed, flow)."""
    key = ["model", "seed", "flow"]
    a = df[(df.kind == kind_a) & (df["mode"] == mode_a) & ((df.eps == eps_a) if eps_a is not None else True)]
    b = df[(df.kind == kind_b) & (df["mode"] == mode_b) & ((df.eps == eps_b) if eps_b is not None else True)]
    keep = key + ["eps", "evaded", "linf_z", "d_out", "attack_cat"] + list(cols)
    return a[keep].merge(b[keep], on=key, suffixes=("_a", "_b"))


def fmt(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


# ------------------------------------------------------------------ analyses
def evasion_table(ds, core):
    rows = []
    for (m, mode, eps), g in core.groupby(["model", "mode", "eps"]):
        r = {"dataset": ds, "model": m, "mode": mode, "eps": eps}
        for kind in ["attack", "attack_fixedq", "attack_budget", "noise", "noise_best100"]:
            k = g[g.kind == kind]
            if not len(k):
                continue
            seed_er = k.groupby("seed").evaded.mean()
            r[f"er_{kind}"] = k.evaded.mean()
            r[f"er_{kind}_seed_sd"] = seed_er.std(ddof=1) if len(seed_er) > 1 else np.nan
            r[f"valid_{kind}"] = k.valid.mean()
            r[f"linf_med_{kind}"] = k.linf_z.median()
            r[f"linf_p90_{kind}"] = k.linf_z.quantile(0.9)
        a = g[g.kind == "attack"]
        er, lo, hi = boot_rate(a, "evaded")
        r.update(er_attack_lo=lo, er_attack_hi=hi, n_flows=len(a), n_seeds=a.seed.nunique(),
                 n_detected_mean=a.groupby("seed").n_detected.first().mean())
        rows.append(r)
    t = pd.DataFrame(rows)
    # Ties between modes at the same budget: CIs overlap or both saturated
    w = t.pivot_table(index=["model", "eps"], columns="mode", values=["er_attack", "er_attack_lo", "er_attack_hi"])
    tie = []
    for (m, eps), r in w.iterrows():
        try:
            u, c = r[("er_attack", "unconstrained")], r[("er_attack", "constrained")]
            ulo, chi = r[("er_attack_lo", "unconstrained")], r[("er_attack_hi", "constrained")]
        except KeyError:
            continue
        tie.append({"model": m, "eps": eps, "er_unc": u, "er_con": c, "gap": u - c,
                    "status": "tie" if abs(u - c) < 1e-9 else ("unc>con (CIs disjoint)" if ulo > chi else
                                                              "unc>con (CIs overlap)" if u > c else "con>=unc")})
    pd.DataFrame(tie).to_csv(TB / f"{ds}_evasion_ties.csv", index=False)
    t.to_csv(TB / f"{ds}_evasion.csv", index=False)
    return t


def equal_budget(ds, core, metrics=("drift_mean", "drift_excess", "topk_overlap", "spearman", "reach_share",
                                     "fixed_drift_mean")):
    rows = []
    for m in core.model.unique():
        for eps in sorted(core.eps.unique()):
            for kind_c, label in [("attack", "constrained"), ("attack_budget", "budget_enforced"),
                                  ("attack_fixedq", "fixed_query")]:
                kind_u = "attack_fixedq" if kind_c == "attack_fixedq" else "attack"
                for met in metrics:
                    p = pair(core[core.model == m], kind_c, "constrained", kind_u, "unconstrained", eps, eps, cols=(met,))
                    if not len(p):
                        continue
                    pv, r = paired_test(p[f"{met}_a"], p[f"{met}_b"])
                    d, lo, hi, rel, rlo, rhi = cluster_boot(p.assign(seed=p.seed), f"{met}_a", f"{met}_b")
                    seed_meds = p.groupby("seed")[[f"{met}_a", f"{met}_b"]].median()
                    rows.append({"dataset": ds, "model": m, "eps": eps, "comparison": label, "metric": met,
                                 "n": len(p), "med_con": p[f"{met}_a"].median(), "med_unc": p[f"{met}_b"].median(),
                                 "mean_con": p[f"{met}_a"].mean(), "mean_unc": p[f"{met}_b"].mean(),
                                 "diff": d, "diff_lo": lo, "diff_hi": hi, "rel": rel, "rel_lo": rlo, "rel_hi": rhi,
                                 "p": pv, "r": r,
                                 "seeds_con_lt_unc": int((seed_meds[f"{met}_a"] < seed_meds[f"{met}_b"]).sum()),
                                 "n_seeds": len(seed_meds)})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for (c, met), idx in t.groupby(["comparison", "metric"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"])
    t.to_csv(TB / f"{ds}_equal_budget.csv", index=False)
    return t


def success_matched(ds, core):
    """(i) flows evading under both modes at the same eps; (ii) budget pairs by evasion rate."""
    rows = []
    for m in core.model.unique():
        cm = core[core.model == m]
        for eps in sorted(cm.eps.unique()):
            p = pair(cm, "attack", "constrained", "attack", "unconstrained", eps, eps, cols=("drift_mean", "drift_excess"))
            p = p[p.evaded_a & p.evaded_b]
            if len(p) < 10:
                continue
            for met in ("drift_mean", "drift_excess"):
                pv, r = paired_test(p[f"{met}_a"], p[f"{met}_b"])
                d, lo, hi, rel, rlo, rhi = cluster_boot(p, f"{met}_a", f"{met}_b")
                rows.append({"dataset": ds, "model": m, "type": "both_evade_same_eps", "eps_con": eps, "eps_unc": eps,
                             "er_con": np.nan, "er_unc": np.nan, "er_gap": np.nan, "metric": met, "n": len(p),
                             "med_con": p[f"{met}_a"].median(), "med_unc": p[f"{met}_b"].median(),
                             "diff": d, "diff_lo": lo, "diff_hi": hi, "rel": rel, "rel_lo": rlo, "rel_hi": rhi,
                             "p": pv, "r": r})
        # budget pairs by evasion rate: for each constrained eps, the unconstrained eps with closest ER
        a = cm[cm.kind == "attack"]
        er = a.groupby(["mode", "eps"]).evaded.mean()
        for ec in sorted(a[a["mode"] == "constrained"].eps.unique()):
            erc = er[("constrained", ec)]
            cands = {eu: er[("unconstrained", eu)] for eu in sorted(a[a["mode"] == "unconstrained"].eps.unique())}
            eu = min(cands, key=lambda e: (abs(cands[e] - erc), e))
            p = pair(cm, "attack", "constrained", "attack", "unconstrained", ec, eu, cols=("drift_mean", "drift_excess"))
            for met in ("drift_mean", "drift_excess"):
                pv, r = paired_test(p[f"{met}_a"], p[f"{met}_b"])
                d, lo, hi, rel, rlo, rhi = cluster_boot(p, f"{met}_a", f"{met}_b")
                rows.append({"dataset": ds, "model": m, "type": "budget_pair_by_er", "eps_con": ec, "eps_unc": eu,
                             "er_con": erc, "er_unc": cands[eu], "er_gap": cands[eu] - erc, "metric": met,
                             "n": len(p), "med_con": p[f"{met}_a"].median(), "med_unc": p[f"{met}_b"].median(),
                             "diff": d, "diff_lo": lo, "diff_hi": hi, "rel": rel, "rel_lo": rlo, "rel_hi": rhi,
                             "p": pv, "r": r})
    t = pd.DataFrame(rows)
    if len(t):
        t["matched_0.05"] = t.er_gap.abs() <= 0.05
        t.loc[t.type == "both_evade_same_eps", "matched_0.05"] = True
        t["p_holm"] = np.nan
        for _, idx in t.groupby(["type", "metric"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"])
    t.to_csv(TB / f"{ds}_success_matched.csv", index=False)
    return t


def nearest_match(cm, key_col, tol, rel=False, kind_c="attack", cols=("drift_mean", "drift_excess", "topk_overlap")):
    """For every constrained output, the unconstrained output of the same flow (any eps) closest in key_col."""
    k = ["model", "seed", "flow"]
    c = cm[(cm.kind == kind_c) & (cm["mode"] == "constrained")]
    u = cm[(cm.kind == "attack") & (cm["mode"] == "unconstrained")]
    keep = k + ["eps", "evaded", key_col] + list(cols)
    mrg = c[keep].merge(u[keep], on=k, suffixes=("_a", "_b"))
    gap = (mrg[f"{key_col}_a"] - mrg[f"{key_col}_b"]).abs()
    if rel:
        gap = gap / np.maximum(np.maximum(mrg[f"{key_col}_a"].abs(), mrg[f"{key_col}_b"].abs()), 1e-12)
    mrg["gap"] = gap
    mrg = mrg[mrg.gap <= tol].sort_values("gap").drop_duplicates(k + ["eps_a"])
    return mrg


def matched_tables(ds, core, sens=False):
    rows = []
    tol_d = [0.05, 0.10, 0.20] if sens else [0.10]
    tol_o = [0.02, 0.05, 0.10] if sens else [0.05]
    for m in core.model.unique():
        cm = core[core.model == m]
        for kind_c in ("attack", "attack_budget"):
            for tol in tol_d:
                mm = nearest_match(cm, "linf_z", tol, kind_c=kind_c)
                for scope, sub in [("all", mm), ("both_evade", mm[mm.evaded_a & mm.evaded_b])]:
                    for met in ("drift_mean", "drift_excess", "topk_overlap"):
                        if len(sub) < 10:
                            continue
                        pv, r = paired_test(sub[f"{met}_a"], sub[f"{met}_b"])
                        d, lo, hi, rel, rlo, rhi = cluster_boot(sub, f"{met}_a", f"{met}_b")
                        rows.append({"dataset": ds, "model": m, "match": "realised_distance", "con_kind": kind_c,
                                     "tol": tol, "scope": scope, "metric": met, "n": len(sub),
                                     "n_flows": sub[["seed", "flow"]].drop_duplicates().shape[0],
                                     "med_con": sub[f"{met}_a"].median(), "med_unc": sub[f"{met}_b"].median(),
                                     "diff": d, "diff_lo": lo, "diff_hi": hi, "rel": rel, "rel_lo": rlo,
                                     "rel_hi": rhi, "p": pv, "r": r})
        for tol in tol_o:
            mm = nearest_match(cm, "d_out", tol, rel=True)
            for scope, sub in [("all", mm), ("both_evade", mm[mm.evaded_a & mm.evaded_b])]:
                for met in ("drift_mean", "drift_excess", "topk_overlap"):
                    if len(sub) < 10:
                        continue
                    pv, r = paired_test(sub[f"{met}_a"], sub[f"{met}_b"])
                    d, lo, hi, rel, rlo, rhi = cluster_boot(sub, f"{met}_a", f"{met}_b")
                    rows.append({"dataset": ds, "model": m, "match": "output_change", "con_kind": "attack",
                                 "tol": tol, "scope": scope, "metric": met, "n": len(sub),
                                 "n_flows": sub[["seed", "flow"]].drop_duplicates().shape[0],
                                 "med_con": sub[f"{met}_a"].median(), "med_unc": sub[f"{met}_b"].median(),
                                 "diff": d, "diff_lo": lo, "diff_hi": hi, "rel": rel, "rel_lo": rlo,
                                 "rel_hi": rhi, "p": pv, "r": r})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for _, idx in t.groupby(["match", "con_kind", "scope", "metric"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"])
    t.to_csv(TB / f"{ds}_matched{'_sensitivity' if sens else ''}.csv", index=False)
    return t


def decomposition(ds, core):
    a = core[core.kind.isin(["attack", "attack_budget", "noise", "noise_best100"])].copy()
    a["exc_share"] = a.drift_excess / a.drift_mean.replace(0, np.nan)
    t = a.groupby(["model", "mode", "kind", "eps"]).agg(
        n=("drift_mean", "size"), drift_med=("drift_mean", "median"), net_med=("drift_net", "median"),
        excess_med=("drift_excess", "median"), excess_share_med=("exc_share", "median"),
        dout_med=("d_out", "median")).reset_index()
    # how much of drift is explained by output change: Spearman(d_out, drift_mean)
    cor = a.groupby(["model", "mode", "kind"]).apply(
        lambda g: pd.Series({"spearman_dout_drift": g[["d_out", "drift_mean"]].corr("spearman").iloc[0, 1]}),
        include_groups=False).reset_index()
    t = t.merge(cor, on=["model", "mode", "kind"], how="left")
    t.to_csv(TB / f"{ds}_decomposition.csv", index=False)
    return t


def noise_baselines(ds, core):
    rows = []
    for (m, mode, eps), g in core.groupby(["model", "mode", "eps"]):
        att = g[g.kind == "attack"].set_index(["seed", "flow"])
        reps = g[g.kind.str.startswith("noise_rep")].pivot_table(index=["seed", "flow"], columns="kind",
                                                                values="drift_mean")
        r = {"dataset": ds, "model": m, "mode": mode, "eps": eps}
        for kind in ["attack", "attack_fixedq", "noise", "noise_best100"]:
            k = g[g.kind == kind]
            if len(k):
                r[f"drift_med_{kind}"] = k.drift_mean.median()
                r[f"er_{kind}"] = k.evaded.mean()
        if len(reps):
            r["noise_rep_med"] = np.median(reps.to_numpy())
            r["noise_rep_within_flow_sd_med"] = np.median(reps.std(axis=1, ddof=1))
            r["noise_rep_across_draw_med_range"] = reps.median().max() - reps.median().min()
        for kind in ["noise", "noise_best100"]:
            p = pair(g, "attack", mode, kind, mode, eps, eps)
            if len(p):
                pv, rr = paired_test(p.drift_mean_a, p.drift_mean_b)
                d, lo, hi, rel, rlo, rhi = cluster_boot(p, "drift_mean_a", "drift_mean_b")
                r.update({f"vs_{kind}_diff": d, f"vs_{kind}_lo": lo, f"vs_{kind}_hi": hi,
                          f"vs_{kind}_rel": rel, f"vs_{kind}_p": pv, f"vs_{kind}_r": rr})
                # success-conditioned: only flows the attack evaded and the noise baseline also evaded
                q = p[p.evaded_a & p.evaded_b]
                if len(q) >= 10:
                    pv2, rr2 = paired_test(q.drift_mean_a, q.drift_mean_b)
                    r.update({f"vs_{kind}_bothevade_n": len(q), f"vs_{kind}_bothevade_med_att": q.drift_mean_a.median(),
                              f"vs_{kind}_bothevade_med_noise": q.drift_mean_b.median(), f"vs_{kind}_bothevade_p": pv2})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_noise.csv", index=False)
    return t


def esi(ds, core):
    rows = []
    for (m, mode, seed), g in core[core.kind == "attack"].groupby(["model", "mode", "seed"]):
        d = g.groupby("eps").drift_mean.mean().sort_index()
        e = np.r_[0.0, d.index.to_numpy()]
        v = np.r_[0.0, d.to_numpy()] / d.iloc[-1]
        rows.append({"dataset": ds, "model": m, "mode": mode, "seed": seed,
                     "esi": 1 - np.trapezoid(v, e) / e[-1]})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_esi.csv", index=False)
    return t


def per_family(ds, core, eps=1.0):
    a = core[(core.kind == "attack") & (core.eps == eps)]
    rows = []
    for (m, cat), g in a.groupby(["model", "attack_cat"]):
        c, u = g[g["mode"] == "constrained"], g[g["mode"] == "unconstrained"]
        p = pair(g, "attack", "constrained", "attack", "unconstrained", eps, eps)
        pv, r = paired_test(p.drift_mean_a, p.drift_mean_b) if len(p) >= 6 else (np.nan, np.nan)
        both = p[p.evaded_a & p.evaded_b]
        rows.append({"dataset": ds, "model": m, "attack_cat": cat, "n_flows": len(c),
                     "n_unique_flows": c.flow_uid.nunique(), "er_con": c.evaded.mean(), "er_unc": u.evaded.mean(),
                     "drift_med_con": c.drift_mean.median(), "drift_med_unc": u.drift_mean.median(),
                     "p": pv, "r": r, "n_both_evade": len(both),
                     "both_med_con": both.drift_mean_a.median() if len(both) else np.nan,
                     "both_med_unc": both.drift_mean_b.median() if len(both) else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_per_family_eps{eps}.csv", index=False)
    # eligible (detected) counts per family in the test set, from flow sampling metadata
    return t


def overlap_stats(ds, core):
    """How many flows appear in more than one seed's sample (repeated flows)."""
    a = core[(core.kind == "attack") & (core.eps == 1.0) & (core["mode"] == "constrained")]
    rows = []
    for m, g in a.groupby("model"):
        cnt = g.groupby("flow_uid").seed.nunique()
        rows.append({"dataset": ds, "model": m, "n_obs": len(g), "n_unique": len(cnt),
                     "n_in_2plus_seeds": int((cnt >= 2).sum()), "n_detected_per_seed":
                     ";".join(str(int(x)) for x in g.groupby("seed").n_detected.first())})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_flow_overlap.csv", index=False)
    return t


def convergence(ds):
    fs = list(CK.glob(f"hist_{ds}_*.csv")) + list((ROOT / "results_rev").glob(f"core_{ds}_history_*.csv"))
    if not fs:
        return pd.DataFrame()
    h = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["model", "seed", "mode", "eps", "search", "iter"])
    t = h.groupby(["model", "mode", "eps", "search", "iter"]).agg(evasion=("evasion", "mean"),
                                                                    mean_score=("mean_score", "mean"),
                                                                    n_seeds=("seed", "nunique")).reset_index()
    t.to_csv(TB / f"{ds}_convergence.csv", index=False)
    # iterations to reach 95% of final evasion
    rows = []
    for (m, mode, eps, s), g in t.groupby(["model", "mode", "eps", "search"]):
        fin = g.evasion.iloc[-1]
        it = g[g.evasion >= 0.95 * fin].iter.min() if fin > 0 else np.nan
        last10 = g[g.iter >= g.iter.max() - 9].evasion
        rows.append({"model": m, "mode": mode, "eps": eps, "search": s, "final_er": fin, "iter_95": it,
                     "gain_last10": last10.iloc[-1] - last10.iloc[0], "n_seeds": g.n_seeds.max()})
    pd.DataFrame(rows).to_csv(TB / f"{ds}_convergence_summary.csv", index=False)
    return t


def thresholds(ds):
    f = list((ROOT / "results_rev").glob(f"thr_{ds}_thresholds_*.csv"))
    out = {}
    if f:
        th = pd.read_csv(f[0])
        th.to_csv(TB / f"{ds}_thresholds.csv", index=False)
        out["thr"] = th
    for tag in ("thr05", "thr01"):
        d = load(f"{tag}_{ds}_")
        if not len(d):
            continue
        ev = d.groupby(["model", "mode", "eps"]).agg(er=("evaded", "mean"), n=("evaded", "size"),
                                                    drift_med=("drift_mean", "median")).reset_index()
        ev["tag"] = tag
        rows = []
        for m in d.model.unique():
            for eps in sorted(d.eps.unique()):
                p = pair(d[d.model == m], "attack", "constrained", "attack", "unconstrained", eps, eps,
                         cols=("drift_mean",))
                if not len(p):
                    continue
                pv, r = paired_test(p.drift_mean_a, p.drift_mean_b)
                dd, lo, hi, rel, rlo, rhi = cluster_boot(p, "drift_mean_a", "drift_mean_b")
                q = p[p.evaded_a & p.evaded_b]
                pv2, r2 = paired_test(q.drift_mean_a, q.drift_mean_b) if len(q) >= 10 else (np.nan, np.nan)
                d2 = cluster_boot(q, "drift_mean_a", "drift_mean_b") if len(q) >= 10 else (np.nan,) * 6
                rows.append({"tag": tag, "model": m, "eps": eps, "n": len(p), "er_con": p.evaded_a.mean(),
                             "er_unc": p.evaded_b.mean(), "med_con": p.drift_mean_a.median(),
                             "med_unc": p.drift_mean_b.median(), "rel": rel, "rel_lo": rlo, "rel_hi": rhi,
                             "p": pv, "r": r, "n_both": len(q),
                             "both_med_con": q.drift_mean_a.median() if len(q) else np.nan,
                             "both_med_unc": q.drift_mean_b.median() if len(q) else np.nan,
                             "both_rel": d2[3], "both_rel_lo": d2[4], "both_rel_hi": d2[5], "both_p": pv2})
        t = pd.DataFrame(rows)
        t.to_csv(TB / f"{ds}_{tag}_compare.csv", index=False)
        out[tag] = t
    return out


def relaxed(ds):
    rows = []
    core = load(f"core_{ds}_")
    for v in ("relaxedA", "relaxedB"):
        d = load(f"{v}_{ds}_")
        if not len(d):
            continue
        for (m, eps), g in d.groupby(["model", "eps"]):
            base = core[(core.model == m) & (core.eps == eps) & (core.kind == "attack")]
            bc = base[base["mode"] == "constrained"].set_index(["seed", "flow"])
            bu = base[base["mode"] == "unconstrained"].set_index(["seed", "flow"])
            gi = g.set_index(["seed", "flow"])
            idx = gi.index.intersection(bc.index).intersection(bu.index)
            rows.append({"dataset": ds, "variant": v, "model": m, "eps": eps, "n": len(gi),
                         "er": gi.evaded.mean(), "valid_relaxed": gi.valid.mean(),
                         "valid_base_schema": gi.valid_base_schema.mean(),
                         "er_con": bc.loc[idx].evaded.mean(), "er_unc": bu.loc[idx].evaded.mean(),
                         "drift_med": gi.drift_mean.median(), "drift_med_con": bc.loc[idx].drift_mean.median(),
                         "drift_med_unc": bu.loc[idx].drift_mean.median(),
                         "reach_med": gi.reach_share.median(), "fixed_drift_med": gi.fixed_drift_mean.median(),
                         "fixed_drift_med_con": bc.loc[idx].fixed_drift_mean.median(),
                         "n_seeds": gi.reset_index().seed.nunique()})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_relaxed.csv", index=False)
    return t


def grids():
    fs = sorted(CK.glob("grid_*.parquet"))
    import re
    keys = sorted({re.match(r"grid_(.+?)_s\d+_", f.name).group(1) for f in fs})
    rows = []
    for key in keys:
        d = load(f"grid_{key}_s")
        d = d[d.dataset == key] if len(d) and "dataset" in d else d
        skipped = [f.name for f in CK.glob(f"grid_{key}_s*_SKIPPED.parquet")]
        if not len(d):
            rows.append({"variant": key, "skipped": ";".join(skipped)})
            continue
        for (m, eps), g in d.groupby(["model", "eps"]):
            a = g[g.kind == "attack"]
            p = pair(g, "attack", "constrained", "attack", "unconstrained", eps, eps)
            pv, r = paired_test(p.drift_mean_a, p.drift_mean_b) if len(p) >= 6 else (np.nan, np.nan)
            dd = cluster_boot(p, "drift_mean_a", "drift_mean_b") if len(p) else (np.nan,) * 6
            q = p[p.evaded_a & p.evaded_b]
            pv2, _ = paired_test(q.drift_mean_a, q.drift_mean_b) if len(q) >= 10 else (np.nan, np.nan)
            d2 = cluster_boot(q, "drift_mean_a", "drift_mean_b") if len(q) >= 10 else (np.nan,) * 6
            n_c = g[(g.kind == "noise") & (g["mode"] == "constrained")].drift_mean.median()
            rows.append({"variant": key, "model": m, "eps": eps, "n": len(p), "n_seeds": a.seed.nunique(),
                         "n_detected": ";".join(str(int(x)) for x in a.groupby("seed").n_detected.first()),
                         "er_con": p.evaded_a.mean(), "er_unc": p.evaded_b.mean(),
                         "valid_con": a[a["mode"] == "constrained"].valid.mean(),
                         "med_con": p.drift_mean_a.median(), "med_unc": p.drift_mean_b.median(),
                         "rel": dd[3], "rel_lo": dd[4], "rel_hi": dd[5], "p": pv, "r": r,
                         "n_both": len(q), "both_rel": d2[3], "both_rel_lo": d2[4], "both_rel_hi": d2[5],
                         "both_p": pv2, "noise_med_con": n_c, "skipped": ";".join(skipped)})
    t = pd.DataFrame(rows)
    t.to_csv(TB / "grid_variants.csv", index=False)
    return t


def explainers(ds):
    d = load(f"explainers_{ds}_")
    if not len(d):
        return pd.DataFrame()
    rows = []
    for (m, ex), g in d.groupby(["model", "explainer"]):
        p = g.pivot_table(index=["seed", "flow"], columns="mode",
                          values=["drift_mean", "topk_overlap", "evaded", "drift_excess"]).dropna()
        a, b = p[("drift_mean", "constrained")], p[("drift_mean", "unconstrained")]
        pv, r = paired_test(a, b)
        pp = pd.DataFrame({"seed": p.index.get_level_values(0), "a": a.values, "b": b.values})
        dd = cluster_boot(pp, "a", "b")
        both = (p[("evaded", "constrained")] > 0) & (p[("evaded", "unconstrained")] > 0)
        pb = pp[both.values]
        pv2, _ = paired_test(pb.a, pb.b) if len(pb) >= 10 else (np.nan, np.nan)
        rows.append({"dataset": ds, "model": m, "explainer": ex, "n": len(p), "med_con": a.median(),
                     "med_unc": b.median(), "rel": dd[3], "rel_lo": dd[4], "rel_hi": dd[5], "p": pv, "r": r,
                     "top5_con": p[("topk_overlap", "constrained")].mean(),
                     "top5_unc": p[("topk_overlap", "unconstrained")].mean(), "n_both": len(pb),
                     "both_med_con": pb.a.median() if len(pb) else np.nan,
                     "both_med_unc": pb.b.median() if len(pb) else np.nan, "both_p": pv2,
                     "con_lt_unc": bool(a.median() < b.median())})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_explainers.csv", index=False)
    return t


def explattack(ds):
    d = load(f"explattack_{ds}_")
    if not len(d):
        return pd.DataFrame()
    rows = []
    for m, g in d.groupby("model"):
        base = g[g.kind == "attack"].set_index(["seed", "flow"])
        unc = load(f"core_{ds}_")
        unc = unc[(unc.model == m) & (unc.kind == "attack") & (unc["mode"] == "unconstrained") & (unc.eps == 1.0)]
        unc = unc.set_index(["seed", "flow"])
        for kind in ("attack", "attack_stealth", "attack_disrupt"):
            k = g[g.kind == kind].set_index(["seed", "flow"])
            idx = k.index.intersection(base.index)
            ev = k.loc[idx].evaded
            pv, r = paired_test(k.loc[idx].drift_mean, base.loc[idx].drift_mean) if kind != "attack" else (np.nan, np.nan)
            ui = idx.intersection(unc.index)
            rows.append({"dataset": ds, "model": m, "kind": kind, "n": len(idx), "er": ev.mean(),
                         "valid": k.loc[idx].valid.mean(), "drift_med": k.loc[idx].drift_mean.median(),
                         "drift_med_base": base.loc[idx].drift_mean.median(),
                         "excess_med": k.loc[idx].drift_excess.median(), "top5": k.loc[idx].topk_overlap.mean(),
                         "rel_vs_base": k.loc[idx].drift_mean.median() / base.loc[idx].drift_mean.median() - 1,
                         "p_vs_base": pv, "r_vs_base": r,
                         "drift_med_evaded": k.loc[idx][ev.values].drift_mean.median() if ev.any() else np.nan,
                         "drift_med_base_evaded": base.loc[idx][ev.values].drift_mean.median() if ev.any() else np.nan,
                         "top5_evaded": k.loc[idx][ev.values].topk_overlap.mean() if ev.any() else np.nan,
                         "top5_base_evaded": base.loc[idx][ev.values].topk_overlap.mean() if ev.any() else np.nan,
                         "drift_med_unc_same_flows": unc.loc[ui].drift_mean.median() if len(ui) else np.nan,
                         "top5_unc_same_flows": unc.loc[ui].topk_overlap.mean() if len(ui) else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(TB / f"{ds}_explattack.csv", index=False)
    return t


def extras(ds, core):
    """RQ3 (evaded vs. not), spill-over onto fixed features, realised distance mean/median."""
    a = core[core.kind == "attack"]
    rows = []
    for (m, mode, eps), g in a.groupby(["model", "mode", "eps"]):
        ev, ne = g[g.evaded], g[~g.evaded]
        p, r = unpaired_test(ev.drift_mean, ne.drift_mean)
        rows.append({"dataset": ds, "model": m, "mode": mode, "eps": eps, "n_ev": len(ev), "n_ne": len(ne),
                     "med_ev": ev.drift_mean.median() if len(ev) else np.nan,
                     "med_ne": ne.drift_mean.median() if len(ne) else np.nan, "p": p, "r": r,
                     "spill_frac": (g.fixed_drift_mean > 1e-12).mean(), "fixed_share_med": (1 - g.reach_share).median(),
                     "linf_mean": g.linf_z.mean(), "linf_med": g.linf_z.median(),
                     "top5_mean": g.topk_overlap.mean(), "spearman_med": g.spearman.median()})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t.to_csv(TB / f"{ds}_extras.csv", index=False)
    return t


def run(ds):
    core = load(f"core_{ds}_")
    if not len(core):
        print("no core results for", ds)
        return
    print(ds, "core rows", len(core), "configs", core.groupby(["model", "seed", "mode", "eps"]).ngroups)
    ev = evasion_table(ds, core)
    eb = equal_budget(ds, core)
    sm = success_matched(ds, core)
    mt = matched_tables(ds, core)
    matched_tables(ds, core, sens=True)
    decomposition(ds, core)
    noise_baselines(ds, core)
    es = esi(ds, core)
    per_family(ds, core)
    extras(ds, core)
    overlap_stats(ds, core)
    convergence(ds)
    thresholds(ds)
    relaxed(ds)
    explainers(ds)
    explattack(ds)
    NUM[ds] = {"configs": int(core.groupby(["model", "seed", "mode", "eps"]).ngroups),
               "esi": es.groupby(["model", "mode"]).esi.agg(["mean", "std"]).round(3).reset_index().to_dict("records")}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for ds in (["unsw", "cic"] if which == "all" else [which]):
        run(ds)
    if which in ("all", "grid"):
        grids()
    with open(ROOT / "results_rev/numbers.json", "w") as f:
        json.dump(NUM, f, indent=2, default=str)
