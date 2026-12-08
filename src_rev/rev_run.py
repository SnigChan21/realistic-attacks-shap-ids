"""Revision experiments. Usage: python rev_run.py <experiment> <dataset-key> [options]

core <ds>        submitted grid re-run with extra outputs: output change, realised distance, flow ids,
                 convergence history; plus budget-enforced constrained attack, fixed-query search,
                 query-matched (best-of-100) noise and 3 repeated noise draws.          (R1.2 R1.3 R3.3 R3.10 R4)
thr <ds>         attacks at a validation-selected operating threshold (5% out-of-fold FPR on
                 the training partition; also 1%).                                         (R1.4 R3.6 R5.4)
relaxed unsw     constrained attacks under relaxed threat models: (A) connection counters
                 increase (extra connections); (B) A + server packets/bytes may increase. (R3.5)
grid <key>       attack + single noise on a variant dataset/model key (no correlation filter,
                 feature ablations, CIC temporal / leave-one-day-out).              (R1.4 R3.7 R3.11 R3.12 R4)
explainers <ds>  path-dependent vs interventional TreeSHAP vs KernelSHAP on a flow subset.  (R3.13 R5.1)
explattack <ds>  constrained attacks that also target the explanation (stealth: evade with
                 minimal drift; disrupt: evade with maximal drift).                         (R5.3)
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).parent))
from rev_common import (ROOT, N_FLOWS, drift_metrics, load_setup, noise, noise_best_of, noise_once,  # noqa: E402
                        pick_flows, random_search, shap_values)

OUT = ROOT / "results_rev"
CK = OUT / "chunks"
CK.mkdir(parents=True, exist_ok=True)
EPS_ALL = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
MODELS = os.environ.get("MODELS", "rf,xgb").split(",")


def load_model(key, mname, seed):
    m = joblib.load(ROOT / f"models/{key}_{mname}_seed{seed}.joblib")
    if hasattr(m, "n_jobs"):
        m.set_params(n_jobs=1)
    return m


def evaluate(tag, S, predict, expl, X0, P0, Xa, base, reach_mask=None, schema=None, tau=0.5):
    schema = schema or S["schema"]
    reach_mask = S["reach_mask"] if reach_mask is None else reach_mask
    midx = S["midx"]
    pa = predict(Xa)
    P1 = shap_values(expl, Xa[:, midx])
    met = drift_metrics(P0, P1, reach_mask)
    linf = np.abs(S["pre"].transform(Xa)[:, midx] - S["pre"].transform(X0)[:, midx]).max(1)
    df = pd.DataFrame({**base, "kind": tag, "p_adv": pa, "evaded": pa < tau, "valid": schema.is_valid(Xa, X0, tol=1e-4),
                       "linf_z": linf, "d_out": np.abs((P1 - P0).sum(1)), **met})
    return df, P1


def setup_model(key, mname, seed, S, tau=0.5, n=N_FLOWS):
    model = load_model(key, mname, seed)
    midx = S["midx"]
    predict = lambda X, m=model: m.predict_proba(X[:, midx])[:, 1]  # noqa: E731
    te = S["te"]
    att = te.label.to_numpy() == 1
    Xatt = te.loc[att, S["feats"]].to_numpy()
    cats = te.loc[att, "attack_cat"].to_numpy()
    pick, n_det = pick_flows(predict, Xatt, seed, tau=tau, n=n)
    X0 = Xatt[pick]
    expl = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    P0 = shap_values(expl, X0[:, midx]) if len(X0) else np.zeros((0, len(midx)))
    return model, predict, expl, X0, P0, pick, cats[pick], n_det


# ------------------------------------------------------------------ core
def exp_core(ds):
    S = load_setup(ds)
    hist_rows = []
    for seed in SEEDS:
        for mname in MODELS:
            ready = None
            for mode in ("unconstrained", "constrained"):
                con = mode == "constrained"
                allowed = S["allowed_con"] if con else S["allowed_unc"]
                for eps in EPS_ALL:
                    cf = CK / f"core_{ds}_s{seed}_{mname}_{mode}_{eps}.parquet"
                    if cf.exists():
                        continue
                    if ready is None:
                        ready = setup_model(ds, mname, seed, S)
                    model, predict, expl, X0, P0, pick, cats, n_det = ready
                    base = {"dataset": ds, "model": mname, "seed": seed, "mode": mode, "eps": eps,
                            "flow": np.arange(len(X0)), "flow_uid": pick, "attack_cat": cats,
                            "p0": predict(X0), "n_detected": n_det}
                    out = []
                    h = []
                    Xa = random_search(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed, history=h)
                    out.append(evaluate("attack", S, predict, expl, X0, P0, Xa, base)[0])
                    hist_rows += [{**r, "dataset": ds, "model": mname, "seed": seed, "mode": mode, "eps": eps,
                                   "search": "stop_at_success"} for r in h]
                    if eps == 1.0:
                        np.savez_compressed(CK / f"adv_{ds}_s{seed}_{mname}_{mode}_1.0.npz", X0=X0, Xa=Xa, pick=pick)
                    h = []
                    Xf = random_search(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed,
                                       stop_at_success=False, history=h)
                    out.append(evaluate("attack_fixedq", S, predict, expl, X0, P0, Xf, base)[0])
                    hist_rows += [{**r, "dataset": ds, "model": mname, "seed": seed, "mode": mode, "eps": eps,
                                   "search": "fixed_query"} for r in h]
                    if con:
                        Xe = random_search(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed,
                                           enforce_budget=True, midx=S["midx"])
                        out.append(evaluate("attack_budget", S, predict, expl, X0, P0, Xe, base)[0])
                    Xn = noise(S["pre"], X0, S["schema"], allowed, eps, con, seed)
                    out.append(evaluate("noise", S, predict, expl, X0, P0, Xn, base)[0])
                    Xb = noise_best_of(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed)
                    out.append(evaluate("noise_best100", S, predict, expl, X0, P0, Xb, base)[0])
                    rng = np.random.default_rng(seed + 30_000)
                    for r in range(3):
                        Xr = noise_once(S["pre"], X0, S["schema"], allowed, eps, con, rng)
                        d, _ = evaluate(f"noise_rep{r}", S, predict, expl, X0, P0, Xr, base)
                        out.append(d)
                    df = pd.concat(out, ignore_index=True)
                    pd.DataFrame([r for r in hist_rows if r["seed"] == seed and r["model"] == mname
                                  and r["mode"] == mode and r["eps"] == eps]).to_csv(
                        CK / f"hist_{ds}_s{seed}_{mname}_{mode}_{eps}.csv", index=False)
                    df.to_parquet(cf, index=False)
                    a = df[df.kind == "attack"]
                    print(f"core {ds} s{seed} {mname} {mode:13s} eps={eps:<4} evade={a.evaded.mean():.3f} "
                          f"drift={a.drift_mean.median():.4f} excess={a.drift_excess.median():.4f}", flush=True)
    if hist_rows:
        pd.DataFrame(hist_rows).to_csv(OUT / f"core_{ds}_history_s{'-'.join(map(str, SEEDS))}.csv", index=False)


# ------------------------------------------------------------------ operating threshold
def oof_threshold(ds, mname, seed, S, fprs=(0.05, 0.01)):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    sys.path.insert(0, str(ROOT / "src"))
    from train import models as zoo
    est = zoo(seed)[mname]
    if hasattr(est, "n_jobs"):
        est.set_params(n_jobs=2)
    tr = S["tr"]
    X, y = tr[S["mfeats"]].to_numpy(), tr.label.to_numpy()
    oof = cross_val_predict(est, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return {f: float(np.quantile(oof[y == 0], 1 - f)) for f in fprs}


def exp_thr(ds):
    S = load_setup(ds)
    thr_rows = []
    for seed in SEEDS:
        for mname in MODELS:
            taus = oof_threshold(ds, mname, seed, S)
            model = load_model(ds, mname, seed)
            te = S["te"]
            p = model.predict_proba(te[S["mfeats"]].to_numpy())[:, 1]
            y = te.label.to_numpy()
            for f, tau in [(0.5, 0.5)] + list(taus.items()):
                thr_rows.append({"dataset": ds, "model": mname, "seed": seed, "target_val_fpr": f, "tau": tau,
                                 "test_fpr": float((p[y == 0] >= tau).mean()), "test_tpr": float((p[y == 1] >= tau).mean()),
                                 "test_acc": float(((p >= tau) == y).mean())})
            for fpr in (0.05, 0.01):
                tau = taus[fpr]
                ready = setup_model(ds, mname, seed, S, tau=tau)
                _, predict, expl, X0, P0, pick, cats, n_det = ready
                for mode in ("unconstrained", "constrained"):
                    con = mode == "constrained"
                    allowed = S["allowed_con"] if con else S["allowed_unc"]
                    for eps in [0.5, 1.0, 2.0]:
                        cf = CK / f"thr{int(fpr * 100):02d}_{ds}_s{seed}_{mname}_{mode}_{eps}.parquet"
                        if cf.exists():
                            continue
                        base = {"dataset": ds, "model": mname, "seed": seed, "mode": mode, "eps": eps, "tau": tau,
                                "target_val_fpr": fpr, "flow": np.arange(len(X0)), "flow_uid": pick, "attack_cat": cats,
                                "p0": predict(X0), "n_detected": n_det}
                        Xa = random_search(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed, tau=tau)
                        d1 = evaluate("attack", S, predict, expl, X0, P0, Xa, base, tau=tau)[0]
                        Xn = noise(S["pre"], X0, S["schema"], allowed, eps, con, seed)
                        d2 = evaluate("noise", S, predict, expl, X0, P0, Xn, base, tau=tau)[0]
                        pd.concat([d1, d2]).to_parquet(cf, index=False)
                        print(f"thr{fpr} {ds} s{seed} {mname} tau={tau:.3f} {mode:13s} eps={eps:<4} "
                              f"evade={d1.evaded.mean():.3f} drift={d1.drift_mean.median():.4f}", flush=True)
    pd.DataFrame(thr_rows).to_csv(OUT / f"thr_{ds}_thresholds_s{'-'.join(map(str, SEEDS))}.csv", index=False)


# ------------------------------------------------------------------ relaxed threat models
def relaxed_schema(S, variant):
    sch = copy.deepcopy(S["schema"])
    ct = [f for f in sch.features if f.startswith("ct_")]
    sch.up = list(dict.fromkeys(list(sch.up) + ct))
    sch.integer = list(dict.fromkeys(list(sch.integer) + ct))
    if variant == "B":
        sch.up = list(dict.fromkeys(list(sch.up) + ["dpkts", "dbytes"]))
        sch.integer = list(dict.fromkeys(list(sch.integer) + ["dpkts", "dbytes"]))
        base_rel, base_ok = sch.relations, sch.relations_ok

        def rel(s, X, X0):
            X = base_rel(s, X, X0)
            dp, db = s.idx["dpkts"], s.idx["dbytes"]
            added = X[:, dp] - X0[:, dp]
            lo = X0[:, db] + 40.0 * added
            X[:, db] = np.clip(X[:, db], lo, np.maximum(X[:, dp] * 1500.0, lo))
            return X

        def ok(s, X, X0, tol):
            added = s.col(X, "dpkts") - s.col(X0, "dpkts")
            lo = s.col(X0, "dbytes") + 40.0 * added
            db = s.col(X, "dbytes")
            return base_ok(s, X, X0, tol) & (db >= lo * (1 - tol) - tol) & \
                (db <= np.maximum(s.col(X, "dpkts") * 1500.0, lo) * (1 + tol) + tol)
        sch.relations, sch.relations_ok = rel, ok
    sch.__post_init__()
    return sch


def exp_relaxed(ds):
    S = load_setup(ds)
    for variant in ("A", "B"):
        sch = relaxed_schema(S, variant)
        reachable = set(sch.controllable) | set(sch.depends_on_controllable())
        rmask = np.array([f in reachable for f in S["mfeats"]])
        allowed = np.array([sch.idx[f] for f in sch.controllable])
        for seed in SEEDS:
            for mname in MODELS:
                ready = None
                for eps in [0.25, 0.5, 1.0, 1.5, 2.0]:
                    cf = CK / f"relaxed{variant}_{ds}_s{seed}_{mname}_{eps}.parquet"
                    if cf.exists():
                        continue
                    if ready is None:
                        ready = setup_model(ds, mname, seed, S)
                    _, predict, expl, X0, P0, pick, cats, n_det = ready
                    base = {"dataset": ds, "model": mname, "seed": seed, "mode": f"relaxed{variant}", "eps": eps,
                            "flow": np.arange(len(X0)), "flow_uid": pick, "attack_cat": cats, "p0": predict(X0)}
                    Xa = random_search(predict, S["pre"], X0, sch, allowed, eps, True, seed)
                    d = evaluate("attack", S, predict, expl, X0, P0, Xa, base, reach_mask=rmask, schema=sch)[0]
                    d["valid_base_schema"] = S["schema"].is_valid(Xa, X0, tol=1e-4)
                    d.to_parquet(cf, index=False)
                    print(f"relaxed{variant} {ds} s{seed} {mname} eps={eps:<4} evade={d.evaded.mean():.3f} "
                          f"valid={d.valid.mean():.2f} drift={d.drift_mean.median():.4f} reach={d.reach_share.median():.2f}",
                          flush=True)


# ------------------------------------------------------------------ variant grids
def exp_grid(key, eps_list=None):
    # compute budget: the temporal split gets the full seed and budget grid; the other robustness
    # variants use seed 0 and two budgets (stated in the paper)
    full = not key.startswith("cic_lodo")  # leave-one-day-out folds: seed 0 and two budgets
    eps_list = eps_list or ((0.25, 0.5, 1.0, 2.0) if full else (0.5, 1.0))
    seeds = SEEDS if full else [0]
    S = load_setup(key)
    for seed in seeds:
        for mname in MODELS:
            ready = None
            for mode in ("unconstrained", "constrained"):
                con = mode == "constrained"
                allowed = S["allowed_con"] if con else S["allowed_unc"]
                for eps in eps_list:
                    cf = CK / f"grid_{key}_s{seed}_{mname}_{mode}_{eps}.parquet"
                    if cf.exists():
                        continue
                    if ready is None:
                        ready = setup_model(key, mname, seed, S)
                        if len(ready[3]) < 50:
                            print(f"grid {key} s{seed} {mname}: only {len(ready[3])} detected attack flows, skipped", flush=True)
                            pd.DataFrame({"dataset": [key], "model": [mname], "seed": [seed], "n_detected": [ready[7]],
                                          "skipped": [True]}).to_parquet(CK / f"grid_{key}_s{seed}_{mname}_SKIPPED.parquet")
                            break
                    _, predict, expl, X0, P0, pick, cats, n_det = ready
                    base = {"dataset": key, "model": mname, "seed": seed, "mode": mode, "eps": eps,
                            "flow": np.arange(len(X0)), "flow_uid": pick, "attack_cat": cats, "p0": predict(X0),
                            "n_detected": n_det}
                    Xa = random_search(predict, S["pre"], X0, S["schema"], allowed, eps, con, seed)
                    d1 = evaluate("attack", S, predict, expl, X0, P0, Xa, base)[0]
                    Xn = noise(S["pre"], X0, S["schema"], allowed, eps, con, seed)
                    d2 = evaluate("noise", S, predict, expl, X0, P0, Xn, base)[0]
                    pd.concat([d1, d2]).to_parquet(cf, index=False)
                    print(f"grid {key} s{seed} {mname} {mode:13s} eps={eps:<4} n={len(X0)} evade={d1.evaded.mean():.3f} "
                          f"drift={d1.drift_mean.median():.4f}", flush=True)
                else:
                    continue
                break


# ------------------------------------------------------------------ alternative explainers
def exp_explainers(ds, n_sub=50):
    S = load_setup(ds)
    midx, rmask = S["midx"], S["reach_mask"]
    bg_rng = np.random.default_rng(123)
    trX = S["tr"][S["mfeats"]].to_numpy()
    bg = trX[bg_rng.choice(len(trX), 100, replace=False)]
    bg_k = shap.kmeans(trX[bg_rng.choice(len(trX), 5000, replace=False)], 10)
    for seed in SEEDS:
        for mname in MODELS:
            cf = CK / f"explainers_{ds}_s{seed}_{mname}.parquet"
            if cf.exists():
                continue
            model = load_model(ds, mname, seed)
            f = lambda Xm, m=model: m.predict_proba(Xm)[:, 1]  # noqa: E731
            explainers = {
                "treeshap_path": shap.TreeExplainer(model, feature_perturbation="tree_path_dependent"),
                "treeshap_interventional": shap.TreeExplainer(model, data=bg, feature_perturbation="interventional",
                                                              model_output="raw"),
                "kernelshap": shap.KernelExplainer(f, bg_k),
            }
            rows = []
            for mode in ("unconstrained", "constrained"):
                z = np.load(CK / f"adv_{ds}_s{seed}_{mname}_{mode}_1.0.npz")
                X0, Xa, pick = z["X0"][:n_sub], z["Xa"][:n_sub], z["pick"][:n_sub]
                evaded = f(Xa[:, midx]) < 0.5
                for ename, ex in explainers.items():
                    t = time.time()
                    if ename == "kernelshap":
                        P0 = np.asarray(ex.shap_values(X0[:, midx], nsamples=1000, silent=True))
                        P1 = np.asarray(ex.shap_values(Xa[:, midx], nsamples=1000, silent=True))
                    else:
                        P0, P1 = shap_values(ex, X0[:, midx]), shap_values(ex, Xa[:, midx])
                    met = drift_metrics(P0, P1, rmask)
                    rows.append(pd.DataFrame({"dataset": ds, "model": mname, "seed": seed, "mode": mode, "eps": 1.0,
                                              "explainer": ename, "flow": np.arange(len(X0)), "flow_uid": pick,
                                              "evaded": evaded, "d_out": np.abs((P1 - P0).sum(1)), **met}))
                    print(f"explainers {ds} s{seed} {mname} {mode:13s} {ename:24s} drift={met['drift_mean'].mean():.4f} "
                          f"top5={met['topk_overlap'].mean():.3f} reach={np.median(met['reach_share']):.2f} "
                          f"({time.time() - t:.0f}s)", flush=True)
            pd.concat(rows).to_parquet(cf, index=False)


# ------------------------------------------------------------------ explanation-targeted attack
def exp_explattack(ds, n_flows=100, extra_iters=30, eps=1.0):
    S = load_setup(ds)
    sch, midx, pre, rmask = S["schema"], S["midx"], S["pre"], S["reach_mask"]
    allowed = S["allowed_con"]
    for seed in SEEDS:
        for mname in MODELS:
            cf = CK / f"explattack_{ds}_s{seed}_{mname}_{eps}.parquet"
            if cf.exists():
                continue
            _, predict, expl, X0, P0, pick, cats, n_det = setup_model(ds, mname, seed, S, n=n_flows)
            base = {"dataset": ds, "model": mname, "seed": seed, "mode": "constrained", "eps": eps,
                    "flow": np.arange(len(X0)), "flow_uid": pick, "attack_cat": cats, "p0": predict(X0)}
            Xs = random_search(predict, pre, X0, sch, allowed, eps, True, seed)   # standard evasion
            out = [evaluate("attack", S, predict, expl, X0, P0, Xs, base)[0]]
            Z0 = pre.transform(X0)
            for goal in ("stealth", "disrupt"):
                rng = np.random.default_rng(seed + 40_000)
                cur = Xs.copy()
                cur_p = predict(cur)
                cur_d = np.abs(shap_values(expl, cur[:, midx]) - P0).mean(1)
                sign = 1.0 if goal == "stealth" else -1.0          # minimise sign * drift
                for t in range(extra_iters):
                    idx = np.flatnonzero(cur_p < 0.5)
                    if not len(idx):
                        break
                    k = max(1, int(round(0.3 * len(allowed))))
                    cols = allowed[np.argsort(rng.random((len(idx), len(allowed))), axis=1)[:, :k]]
                    Zc = pre.transform(cur[idx])
                    rows_ = np.repeat(np.arange(len(idx)), k)
                    Zc[rows_, cols.ravel()] = (Z0[idx][rows_, cols.ravel()] +
                                               rng.uniform(-eps, eps, size=len(rows_)))
                    Zc = Z0[idx] + np.clip(Zc - Z0[idx], -eps, eps)
                    Xc = sch.project(pre.inverse(Zc), X0[idx])
                    p = predict(Xc)
                    d = np.abs(shap_values(expl, Xc[:, midx]) - P0[idx]).mean(1)
                    better = (p < 0.5) & (sign * d < sign * cur_d[idx])
                    u = idx[better]
                    cur[u], cur_p[u], cur_d[u] = Xc[better], p[better], d[better]
                out.append(evaluate(f"attack_{goal}", S, predict, expl, X0, P0, cur, base)[0])
            df = pd.concat(out, ignore_index=True)
            df.to_parquet(cf, index=False)
            g = df[df.evaded].groupby("kind").drift_mean.median().round(4).to_dict()
            print(f"explattack {ds} s{seed} {mname} evaded-flow median drift {g}", flush=True)


if __name__ == "__main__":
    exp, key = sys.argv[1], sys.argv[2]
    t0 = time.time()
    {"core": exp_core, "thr": exp_thr, "relaxed": exp_relaxed, "grid": exp_grid, "explainers": exp_explainers,
     "explattack": exp_explattack}[exp](key)
    print(f"DONE {exp} {key} in {time.time() - t0:.0f}s", flush=True)
