# SHAP Stability of Intrusion Detectors Under Constraint-Satisfying Versus Unconstrained Feature-Space Adversarial Perturbations

Code, data identifiers and per-flow results for the paper by Jagadeesh Gopal (School of Computer Science Engineering and Information Systems, Vellore Institute of Technology, Vellore, India) and Snigda Chandanala (Department of Information Technology, Vellore Institute of Technology, Vellore, India).

**Release v2.0** is the revised version, prepared in response to the IEEE Access reviews. The submitted version is release v1.0. Its README is kept in `docs/README_v1.md`.

---

## 1. Summary

We compare TreeSHAP explanation drift of Random Forest (RF) and XGBoost (XGB) intrusion detectors on deduplicated UNSW-NB15 and CIC-IDS2017. The same score-based black-box search runs in two modes:

* **unconstrained**: every model feature may move within an L∞ budget ε in a standardised log space;
* **constrained**: only client-side features may move, and every candidate is projected onto a domain-constraint schema (monotonicity, ranges, integrality, byte–packet relations, recomputed derived features). We call the outputs **constraint-satisfying feature vectors**. They are *not* replayed as packets, so all conclusions concern schema-constrained feature-space perturbations.

Main results of v2.0:

* At equal nominal budget (ε ≤ 1.0), median drift is lower under the constrained mode: by 24–51% on UNSW-NB15 and 22–51% on CIC-IDS2017. This holds with a budget-enforced constrained attack, without early stopping, at validation-selected thresholds, without correlation filtering, after removing other high-importance features, on a temporal CIC-IDS2017 split and under interventional TreeSHAP and KernelSHAP.
* Drift closely follows the change of the model output, which SHAP's local accuracy partly requires. Among flows that evade under both modes, drift differs by at most 11% on UNSW-NB15 and is mostly 5–19% lower on CIC-IDS2017. At matched output change, total drift is nearly equal. These comparisons are descriptive.
* A query-matched random search (best of 100 random perturbations) produces as much drift as the adversarial search.
* The constrained mode puts most drift on attacker-reachable features, but still shifts credit onto features it never changes (spill-over). The spill-over also appears under interventional TreeSHAP.
* On UNSW-NB15, the attacker-settable source TTL drives most of both evasion and drift.
* On CIC-IDS2017, detectors trained without a given attack day almost never detect that day's attacks (leave-one-day-out).

## 2. Repository layout

```
src/                     pipeline of the submitted version (v1.0), unchanged
  schema.py              constraint schemas (UNSW-NB15: 22 features, CIC-IDS2017: 15 features)
  preprocess_unsw.py     cleaning and deduplication of UNSW-NB15
  preprocess_cic.py      cleaning, deduplication and sampling of CIC-IDS2017 (random split)
  train.py               RF and XGB detectors, 3 seeds
  attack_explain.py      v1.0 attacks and TreeSHAP drift
  analyze.py, plot_colour.py
src_rev/                 additions of the revision (v2.0)
  rev_common.py          search with budget enforcement / fixed queries / convergence history,
                         noise baselines (single, repeated, best-of-100), drift metrics incl. decomposition
  rev_run.py             experiments: core, thr, relaxed, grid, explainers, explattack
  preprocess_cic_temporal.py  temporal and leave-one-day-out CIC-IDS2017 splits
  make_variants.py       no-correlation-filter and feature-removal variants
  make_split_ids.py      flow identifiers of every split + SHA-256 checksums (verified to regenerate the data)
  analyze_rev.py         all statistics (cluster bootstrap, matching, decomposition, per family, ...)
  make_tables.py         LaTeX tables of the paper, generated from results_rev/tables
  plot_rev.py            figures of the paper
data/splits/             identifiers of every split (source file and row) and SHA256SUMS.txt
results_submitted/       results of v1.0
results_rev/chunks/      per-flow results of v2.0 (parquet), one file per configuration
results_rev/tables/      every number reported in the revised paper
results_rev/figures/     figures of the revised paper
```

## 3. Reproducing v2.0

Environment: Python 3.12+, packages pinned in `requirements.txt`. scikit-learn 1.8.0 is required to reproduce the RF results exactly. CPU only (2 cores are enough). Set `OMP_NUM_THREADS=1`.

Data: put `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` (official partitions) and `MachineLearningCSV.zip` (CIC-IDS2017) into the folder given by `RAW`/`ZIP` in `src/preprocess_*.py`.

```bash
pip install -r requirements.txt
# 1. data (main splits, then the revision's splits and variants)
python src/preprocess_unsw.py && python src/preprocess_cic.py
python src_rev/preprocess_cic_temporal.py
python src_rev/make_variants.py
python src_rev/make_split_ids.py          # checks the processed files against data/splits
# 2. detectors (3 seeds each)
for k in unsw cic unsw_nosttl unsw_nocorr cic_nocorr unsw_drop_ct_srv_dst unsw_drop_dttl unsw_drop_dmean \
         cic_drop_dst_port cic_drop_bwd_bytes cic_drop_init_win_bwd cic_temporal \
         cic_lodo_tue cic_lodo_wed cic_lodo_thu_am cic_lodo_thu_pm cic_lodo_fri_am cic_lodo_fri_portscan cic_lodo_fri_ddos; do
  python src/train.py $k; done
# 3. experiments (resumable: finished configurations are skipped)
cd src_rev
python rev_run.py core unsw;  python rev_run.py core cic
python rev_run.py thr unsw;   python rev_run.py thr cic
python rev_run.py relaxed unsw
for k in cic_temporal unsw_nocorr cic_nocorr unsw_drop_ct_srv_dst unsw_drop_dttl unsw_drop_dmean \
         cic_drop_dst_port cic_drop_bwd_bytes cic_drop_init_win_bwd cic_lodo_tue cic_lodo_wed cic_lodo_thu_am \
         cic_lodo_thu_pm cic_lodo_fri_am cic_lodo_fri_portscan cic_lodo_fri_ddos; do python rev_run.py grid $k; done
python rev_run.py explainers unsw; python rev_run.py explainers cic
python rev_run.py explattack unsw; python rev_run.py explattack cic
# 4. statistics, tables, figures
python analyze_rev.py all && python make_tables.py && python plot_rev.py unsw cic
```

Approximate run time on 2 CPU cores: about 6 hours in total. RF configurations dominate: the TreeSHAP cost grows with tree depth.

Reproducibility checks performed for v2.0:
* preprocessing reproduces the cleaning logs of v1.0;
* `train.py` reproduces the clean-performance tables of v1.0 exactly;
* the core attacks reproduce the per-flow drift of v1.0 (absolute difference ≈ 1e-16).

## 4. Design details

* **Budgets and seeds**: ε ∈ {0.1, 0.25, 0.5, 1.0, 1.5, 2.0}; 300 detected test attack flows per detector and seed; seeds 0–2.
* **Controls**:
  * budget-enforced constrained attack (realised L∞ over model features ≤ ε);
  * fixed-query search (100 iterations, no stopping at first evasion);
  * convergence history;
  * random baselines: one draw, three repeated draws and best-of-100.
* **Drift decomposition**: mean drift D̄ = D_out + D_exc, where D_out = |Σ Δφ_i| / m is implied by the output change (local accuracy) and D_exc is redistribution.
* **Statistics**:
  * Wilcoxon / Mann–Whitney tests with rank-biserial r and Holm correction;
  * a two-stage cluster bootstrap (seed-level runs, then whole flows; 2,000 replicates) for all CIs;
  * matching with explicit tolerances: realised distance ±0.10, evasion-rate gap ≤ 0.05, output change ±5%. Sensitivity to these tolerances is in `results_rev/tables/*_matched_sensitivity.csv`.
* **Operating thresholds**: from five-fold out-of-fold training scores, for 5% and 1% target FPR.
* **Relaxed threat models (UNSW-NB15)**:
  * A: connection-history counters may also increase;
  * B: additionally, server packets and bytes may increase (40 B to MTU per packet).
* **Alternative explainers**: on 50 flows per run at ε = 1.0.
  * Interventional TreeSHAP: 100 background flows, raw model output.
  * KernelSHAP: probability output, k-means background of 10, 1,000 samples.
* **Explanation-targeted attack**: 30 extra iterations on evaded flows, minimising (stealth) or maximising (disrupt) drift while keeping evasion; 100 flows per run, ε = 1.0.

## 5. Limitations

* No packet replay: constrained outputs satisfy the schema but were not reconstructed as packets or checked for retained malicious functionality.
* No production deployment and no study with analysts.
* Two tree-ensemble detectors, two laboratory datasets and one black-box search.
* Three seeds per detector, so seed-level uncertainty is approximate.

## 6. Credits, licence and AI disclosure

MIT licence (see `LICENSE`). The constraint schemas are adapted from the open-source FEINT repository (https://github.com/rakshit-737/feint-adversarial-ids, MIT licence). The datasets are UNSW-NB15 (Moustafa and Slay, 2015) and CIC-IDS2017 (Sharafaldin et al., 2018). The authors used Claude (Anthropic) for coding and experiment assistance and verified all code and results.

## Post-acceptance analyses (release v2.1)

Release v2.1 adds the statistics requested in the final review round. No attacks were rerun. All
numbers are computed from saved per-flow records: `results_rev/chunks/` (release v2.0) for most
tables, and `results/tables/unsw_nosttl_all_seeds_per_flow_results.csv.gz` for the two no-TTL tables
(`nosttl_summary.csv`, `nosttl_paired.csv`).

```
cd src_rev
pip install statsmodels pyarrow
NBOOT=2000 python stats_accept.py      # evasion-rate CIs, seed-aware mixed models, equivalence checks
NBOOT=2000 python stats_accept2.py     # envelope evasion, fixed-query vs best-of-100, bounded metrics, no-TTL
python make_tables_accept.py <out_dir> <dir_with_accepted_tables>   # LaTeX tables
```

Outputs (`results_rev/tables_accept/`):

| File | Content |
|------|---------|
| `evasion_ci.csv` | Evasion rate with 95% two-stage cluster-bootstrap CI for every search variant (Tables 4 and 13) |
| `equal_budget_mixed.csv` | Constrained vs. unconstrained drift: seed-adjusted geometric-mean ratio, 95% CI, mixed-model p (t test, 2 df), Holm |
| `bounded_metrics_mixed.csv` | Same for top-5 overlap, rank correlation and reachable-drift share |
| `success_matched_equivalence.csv` | Flows that evade under both modes: mixed-model ratio and 90% CI for the equivalence check |
| `extras_mixed.csv` | Evaded vs. non-evaded flows within a mode (mixed model) |
| `budget_envelope.csv` | Budget-enforced evasion and its lower bound from nested budgets |
| `fixedq_vs_best100.csv` | Fixed-query search vs. query-matched random baseline (Table 15) |
| `nosttl_summary.csv`, `nosttl_paired.csv` | UNSW-NB15 without source TTL, all metrics (Table 16) |

Mixed models: random intercept for the trained detector (seed); paired comparisons use the per-flow log
ratio with an offset of 1% of the pooled median; bounded measures use per-flow differences; REML,
Powell optimiser; p-values from t tests with (detectors - 1) = 2 degrees of freedom.
