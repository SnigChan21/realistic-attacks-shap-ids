"""Shared machinery for the revision experiments.

Extends the original attack (src/attack_explain.py) with options requested in review:
  * enforce_budget  - joint enforcement of feasibility and the L_inf budget: after projection,
                      candidates whose realised distance in the model-feature z-space exceeds eps
                      are rejected (R1.2, R3.3, R4)
  * stop_at_success - False runs every flow for the full query budget (fixed-query evaluation),
                      continuing to lower the score after evasion (R1.2, R3.10)
  * tau             - decision threshold defining detection/evasion (operating threshold, R1.4, R3.6, R5.4)
  * history         - per-iteration evasion rate and mean score (convergence checks)
With all options at their defaults the search is identical to the submitted one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from schema import CIC_SCHEMA, UNSW_SCHEMA  # noqa: E402

TOPK = 5
ITERS = 100
N_FLOWS = 300


class LogZ:
    def fit(self, X):
        L = np.log1p(np.maximum(X, 0))
        self.mu, self.sigma = L.mean(0), L.std(0) + 1e-9
        return self

    def transform(self, X):
        return (np.log1p(np.maximum(X, 0)) - self.mu) / self.sigma

    def inverse(self, Z):
        return np.expm1(Z * self.sigma + self.mu).clip(min=0)


def random_search(predict, pre, X, schema, allowed, eps, constrained, seed, iters=ITERS, p_init=0.5,
                  enforce_budget=False, midx=None, stop_at_success=True, tau=0.5, history=None):
    rng = np.random.default_rng(seed)
    Z0 = pre.transform(X)
    cur_X, cur_Z = X.copy(), Z0.copy()
    cur_p = predict(cur_X)
    mcols = np.asarray(midx) if midx is not None else np.arange(X.shape[1])
    for t in range(iters):
        active = (cur_p >= tau) if stop_at_success else np.ones(len(X), bool)
        if history is not None:
            history.append({"iter": t, "evasion": float((cur_p < tau).mean()), "mean_score": float(cur_p.mean())})
        if not active.any():
            break
        frac = p_init * (1 - t / iters) + 0.05
        k = max(1, int(round(frac * len(allowed))))
        idx = np.flatnonzero(active)
        D = np.zeros((len(idx), Z0.shape[1]))
        cols = allowed[np.argsort(rng.random((len(idx), len(allowed))), axis=1)[:, :k]]
        rows = np.repeat(np.arange(len(idx)), k)
        scale = rng.choice([0.25, 0.5, 1.0], size=(len(idx), 1))
        D[rows, cols.ravel()] = (rng.choice([-1.0, 1.0], size=(len(idx), k)) * eps * scale).ravel()
        Zc = cur_Z[idx].copy()
        sel = D != 0
        Zc[sel] = (Z0[idx] + D)[sel]
        Zc = Z0[idx] + np.clip(Zc - Z0[idx], -eps, eps)
        Xc = pre.inverse(Zc)
        if constrained:
            Xc = schema.project(Xc, X[idx])
            Zc = pre.transform(Xc)
        else:
            keep = ~np.isin(np.arange(X.shape[1]), allowed)
            Xc[:, keep] = X[idx][:, keep]
        p = predict(Xc)
        if enforce_budget:
            real = np.abs(pre.transform(Xc)[:, mcols] - Z0[idx][:, mcols]).max(1)
            p = np.where(real <= eps + 1e-9, p, np.inf)
        better = p < cur_p[idx]
        upd = idx[better]
        cur_Z[upd], cur_X[upd], cur_p[upd] = Zc[better], Xc[better], p[better]
    if history is not None:
        history.append({"iter": iters, "evasion": float((cur_p < tau).mean()), "mean_score": float(cur_p.mean())})
    if constrained:
        cur_X = schema.project(cur_X, X)
    return cur_X


def noise_once(pre, X, schema, allowed, eps, constrained, rng):
    Z0 = pre.transform(X)
    Z = Z0.copy()
    Z[:, allowed] += rng.uniform(-eps, eps, size=(len(X), len(allowed)))
    Xn = pre.inverse(Z)
    if constrained:
        return schema.project(Xn, X)
    keep = ~np.isin(np.arange(X.shape[1]), allowed)
    Xn[:, keep] = X[:, keep]
    return Xn


def noise(pre, X, schema, allowed, eps, constrained, seed):
    """The submitted single-draw noise baseline (identical random stream)."""
    return noise_once(pre, X, schema, allowed, eps, constrained, np.random.default_rng(seed + 10_000))


def noise_best_of(predict, pre, X, schema, allowed, eps, constrained, seed, n=ITERS):
    """Query-matched noise: n independent random draws, keep the lowest-score one (no adaptivity)."""
    rng = np.random.default_rng(seed + 20_000)
    best_X, best_p = X.copy(), np.full(len(X), np.inf)
    for _ in range(n):
        Xn = noise_once(pre, X, schema, allowed, eps, constrained, rng)
        p = predict(Xn)
        b = p < best_p
        best_X[b], best_p[b] = Xn[b], p[b]
    return best_X


def shap_values(explainer, X):
    v = explainer.shap_values(X, check_additivity=False)
    if isinstance(v, list):
        v = v[1]
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[:, :, 1]
    return v


def drift_metrics(P0, P1, reach_mask):
    d = np.abs(P1 - P0)
    m = P0.shape[1]
    net = np.abs((P1 - P0).sum(1))                       # |sum dphi| = |change in explained output| (local accuracy)
    out = {
        "drift_mean": d.mean(1),
        "drift_net": net / m,                             # part of mean drift forced by the output change
        "drift_excess": (d.sum(1) - net) / m,             # redistribution beyond what the output change requires
        "reach_share": d[:, reach_mask].sum(1) / (d.sum(1) + 1e-12),
        "fixed_drift_mean": d[:, ~reach_mask].mean(1),
    }
    top0 = np.argsort(-np.abs(P0), axis=1)[:, :TOPK]
    top1 = np.argsort(-np.abs(P1), axis=1)[:, :TOPK]
    out["topk_overlap"] = np.array([len(set(a) & set(b)) / TOPK for a, b in zip(top0, top1)])
    out["spearman"] = np.array([spearmanr(np.abs(a), np.abs(b)).statistic for a, b in zip(P0, P1)])
    return out


def load_setup(ds, cleaning_tag=None):
    """Data, schema, preprocessing and index sets for a dataset key (unsw, cic, unsw_nosttl, ...)."""
    schema = CIC_SCHEMA if ds.startswith("cic") else UNSW_SCHEMA
    log = json.load(open(ROOT / f"results/tables/{cleaning_tag or ds}_cleaning_log.json"))
    mfeats = log["model_features"]
    feats = schema.features
    midx = [schema.idx[f] for f in mfeats]
    tr = pd.read_csv(ROOT / f"data/processed/{ds}_train.csv")
    te = pd.read_csv(ROOT / f"data/processed/{ds}_test.csv")
    pre = LogZ().fit(tr[feats].to_numpy())
    reachable = set(schema.controllable) | set(schema.depends_on_controllable())
    return {"schema": schema, "mfeats": mfeats, "feats": feats, "midx": midx, "tr": tr, "te": te, "pre": pre,
            "allowed_unc": np.array(midx), "allowed_con": np.array([schema.idx[f] for f in schema.controllable]),
            "reach_mask": np.array([f in reachable for f in mfeats])}


def pick_flows(predict, Xatt, seed, tau=0.5, n=N_FLOWS):
    det = predict(Xatt) >= tau
    rng = np.random.default_rng(seed)
    return rng.choice(np.flatnonzero(det), size=min(n, int(det.sum())), replace=False), int(det.sum())
