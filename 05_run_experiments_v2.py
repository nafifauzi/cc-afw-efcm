"""
05_run_experiments_v2.py (Major Revision R2 — Full Reproducible Parallel Suite)
Directly resolves Major Concerns M1, M2, M4, M5, M6, M7, M8, M9, M12 and Minor Concerns 7, 8, 11, 15, 17:
- Part 0: Zero-leakage held-out hyperparameter calibration (Iris + Seeds + SynthHighD)
          + Equal-budget unsupervised Robust-Silhouette selection check across all 11 test datasets.
- Part 1: Main Benchmark — 11 independent UCI test datasets (d up to 256, n up to 2310)
          x 5 regimes (Clean, Cellwise Moderate 2.5-4 s.d., Cellwise Gross 8-12 s.d.,
          Casewise 10% [both inliers-only & all-points], Mixed Same-Scale Correlated AR(1) + Cellwise)
          x 11 methods (equal Robust-Core seeding) x 20 runs (5 contam seeds x 4 init seeds).
- Part 2: Breakdown curves over contamination rates (0-30%) x magnitudes (moderate 3 s.d. vs gross 10 s.d.).
- Part 3: Theorem 2(b) empirical converged max|ln(w'/w)| vs theoretical one-step bound + weight entropy.
- Part 4: Per-dataset scale-matched ablation study + fuzziness (PC / PE_norm) sweep across lambda.
- Part 5: Extended sensitivity sweeps (kappa up to 10 with active delta_M floor fraction, lambda, gamma,
          delta_M, core_quantile) + exact log-scale J^(t)-J^(t+1) convergence traces.
- Part 6: Wall-clock scaling curves in n and d.

Uses joblib.Parallel(n_jobs=-1) across all CPU cores; saves ./results/experiment_logs_v2.json.
"""

import json
import os
import platform
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
_pm = import_module("03_proposed_method")
_bl = import_module("04_baselines")

CCAFWEFCM = _pm.CCAFWEFCM
compute_robust_scales = _pm.compute_robust_scales
robust_core_kmeans_pp_init = _pm.robust_core_kmeans_pp_init
kmeans_pp_init = _pm.kmeans_pp_init

METHOD_NAMES = [
    "FCM", "PFCM", "EWFCM", "ERFCM", "KFCM-G", "L1WMFCM",
    "NC-FCM", "TFCM", "Win-EWFCM", "Win-ERFCM", "CellRFCM", "CC-AFW-EFCM"
]


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    n_cls = max(len(classes), len(clusters))
    cls_map = {v: i for i, v in enumerate(classes)}
    clu_map = {v: i for i, v in enumerate(clusters)}
    cost = np.zeros((n_cls, n_cls), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cost[cls_map[yt], clu_map[yp]] += 1
    r, c = linear_sum_assignment(-cost)
    return float(cost[r, c].sum() / len(y_true))


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray = None) -> Dict[str, float]:
    if mask is not None:
        yt, yp = y_true[mask], y_pred[mask]
    else:
        yt, yp = y_true, y_pred
    return {
        "ARI": float(adjusted_rand_score(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "ACC": clustering_accuracy(yt, yp),
    }


def robust_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Unsupervised internal validity: silhouette score on MAD-winsorized (+/-3.5) coordinates."""
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= len(labels):
        return -1.0
    med, sc = compute_robust_scales(X)
    Z = np.clip((X - med[None, :]) / sc[None, :], -3.5, 3.5)
    try:
        return float(silhouette_score(Z, labels))
    except Exception:
        return -1.0


def prepare_regime_v2(
    X_raw: np.ndarray,
    regime: str,
    contam_seed: int = 101,
    rate: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Strictly unsupervised preprocessing and multi-realization contamination generator.
    Returns (X_out, inlier_mask, d_orig).
    """
    rng = np.random.default_rng(contam_seed)
    X_std = StandardScaler().fit_transform(X_raw)
    n, d = X_std.shape
    inlier_mask = np.ones(n, dtype=bool)

    if regime == "clean":
        return X_std, inlier_mask, d

    elif regime == "cellwise_mod":
        # Moderate cellwise outliers: 2.5 to 4.0 s.d. (M7)
        X_cor = X_std.copy()
        n_cells = int(round(rate * n * d))
        if n_cells > 0:
            idx = rng.choice(n * d, size=n_cells, replace=False)
            X_cor.ravel()[idx] = rng.choice([-1.0, 1.0], size=n_cells) * rng.uniform(2.5, 4.0, size=n_cells)
        return X_cor, inlier_mask, d

    elif regime == "cellwise_gross":
        # Gross cellwise outliers: 8.0 to 12.0 s.d.
        X_cor = X_std.copy()
        n_cells = int(round(rate * n * d))
        if n_cells > 0:
            idx = rng.choice(n * d, size=n_cells, replace=False)
            X_cor.ravel()[idx] = rng.choice([-1.0, 1.0], size=n_cells) * rng.uniform(8.0, 12.0, size=n_cells)
        return X_cor, inlier_mask, d

    elif regime == "casewise_10":
        # Casewise outliers: 10% rows corrupted across all coordinates
        X_cor = X_std.copy()
        n_out = max(1, int(round(rate * n)))
        out_rows = rng.choice(n, size=n_out, replace=False)
        X_cor[out_rows] = rng.choice([-1.0, 1.0], size=(n_out, d)) * rng.uniform(8.0, 12.0, size=(n_out, d))
        inlier_mask[out_rows] = False
        return X_cor, inlier_mask, d

    elif regime == "mixed_same_scale":
        # Unbiased mixed noisy (M7): same-scale (sd=1.0) AR(1) correlated (rho=0.5) nuisance features
        # + 10% moderate-to-gross cellwise outliers +/- U(3.0, 8.0)
        d_noise = max(5, min(d // 2, 60))
        idx_n = np.arange(d_noise)
        cov = 0.5 ** np.abs(idx_n[:, None] - idx_n[None, :])
        L_chol = np.linalg.cholesky(cov)
        X_noise = rng.standard_normal((n, d_noise)) @ L_chol.T
        X_comb = np.hstack([X_std, X_noise])
        n_cells = int(round(rate * X_comb.size))
        if n_cells > 0:
            idx = rng.choice(X_comb.size, size=n_cells, replace=False)
            X_comb.ravel()[idx] = rng.choice([-1.0, 1.0], size=n_cells) * rng.uniform(3.0, 8.0, size=n_cells)
        return X_comb, inlier_mask, d

    else:
        raise ValueError(f"Unknown regime: {regime}")


def build_all_models(c: int, seed: int, prop_cfg: Tuple[float, float, float]) -> Dict[str, object]:
    lam_p, gam_p, kap_p = prop_cfg
    return {
        "FCM": _bl.FCM(c, m=2.0, random_state=seed),
        "PFCM": _bl.PFCM(c, m=2.0, eta=2.0, a=5.0, b=0.5, random_state=seed),
        "EWFCM": _bl.EWFCM(c, m=2.0, gamma=0.5, random_state=seed),
        "ERFCM": _bl.ERFCM(c, lam_scale=0.05, random_state=seed),
        "KFCM-G": _bl.KFCMG(c, m=2.0, kappa=1.5, random_state=seed),
        "L1WMFCM": _bl.L1WMFCM(c, m=2.0, random_state=seed),
        "NC-FCM": _bl.NCFCM(c, m=2.0, lam_nc=2.0, random_state=seed),
        "TFCM": _bl.TFCM(c, m=2.0, alpha_trim=0.10, random_state=seed),
        "Win-EWFCM": _bl.WinEWFCM(c, m=2.0, gamma=0.5, clip_k=3.5, random_state=seed),
        "Win-ERFCM": _bl.WinERFCM(c, lam_scale=0.05, clip_k=3.5, random_state=seed),
        "CellRFCM": _bl.CellRFCM(c, m=2.0, c_cell=2.5, random_state=seed),
        "CC-AFW-EFCM": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, delta_M=0.05, random_state=seed),
    }


def summarize_array(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    q75, q25 = np.percentile(a, [75, 25])
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "iqr": float(q75 - q25),
    }


def run_heldout_calibration() -> Dict:
    """
    Part 0 (M6): Calibrate universal defaults strictly on 3 held-out calibration datasets
    (Iris, Seeds, and a synthetic d=50, c=5 sparse+noisy Gaussian mixture) — ZERO overlap with the 11 test datasets.
    """
    cal_tasks = []
    for name in ["Iris", "Seeds"]:
        arr = np.load(DATA_DIR / f"{name}.npz")
        cal_tasks.append((name, arr["X"], arr["y"], int(len(np.unique(arr["y"])))))

    # Held-out synthetic high-d sparse mixture (n=300, d=50, c=5, 10 zero-inflated cols + 10 noise cols)
    rng = np.random.default_rng(2026)
    n_s, c_s = 300, 5
    y_s = np.repeat(np.arange(c_s), n_s // c_s)
    centers_s = rng.uniform(-2.5, 2.5, size=(c_s, 30))
    X_sig = centers_s[y_s] + rng.normal(0.0, 0.7, size=(n_s, 30))
    X_sparse = (rng.uniform(0, 1, size=(n_s, 10)) < 0.06).astype(float) * rng.uniform(1.0, 3.0, size=(n_s, 10))
    X_noise = rng.normal(0.0, 1.0, size=(n_s, 10))
    X_syn = np.hstack([X_sig, X_sparse, X_noise])
    cal_tasks.append(("SynthCal50", X_syn, y_s, c_s))

    grid_lam = [0.03, 0.05, 0.08]
    grid_gam = [0.15, 0.25, 0.40]
    grid_kap = [1.00, 1.25, 1.50]

    def eval_cfg(lam, gam, kap):
        scores = []
        pcs, pes = [], []
        for _, X_raw, y, c in cal_tasks:
            for reg in ["clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"]:
                X, mask, _ = prepare_regime_v2(X_raw, reg, contam_seed=777)
                for sd in range(3):
                    mdl = CCAFWEFCM(c, lam=lam, gamma=gam, kappa=kap, random_state=sd).fit(X)
                    scores.append(adjusted_rand_score(y[mask], mdl.labels_[mask]))
                    pcs.append(mdl.pc_); pes.append(mdl.pe_norm_)
        return {
            "lam": lam, "gamma": gam, "kappa": kap,
            "mean_cal_ARI": float(np.mean(scores)),
            "mean_cal_PC": float(np.mean(pcs)),
            "mean_cal_PE": float(np.mean(pes)),
        }

    combos = [(l, g, k) for l in grid_lam for g in grid_gam for k in grid_kap]
    grid_res = Parallel(n_jobs=-1)(delayed(eval_cfg)(l, g, k) for l, g, k in combos)
    grid_res.sort(key=lambda r: r["mean_cal_ARI"], reverse=True)
    best = grid_res[0]
    return {
        "calibration_datasets": ["Iris", "Seeds", "SynthCal50 (n=300, d=50, c=5)"],
        "grid_size": len(combos),
        "selected_defaults": {"lam": best["lam"], "gamma": best["gamma"], "kappa": best["kappa"]},
        "best_cal_ARI": best["mean_cal_ARI"],
        "top5": grid_res[:5],
    }


def _run_one_dataset_regime(
    ds_name: str,
    X_raw: np.ndarray,
    y: np.ndarray,
    c: int,
    reg: str,
    prop_cfg: Tuple[float, float, float],
) -> Tuple[str, str, dict]:
    """Worker executed in parallel across (dataset, regime) pairs."""
    if reg == "clean":
        run_pairs = [(101, s) for s in range(20)]
    else:
        # 5 independent contamination realizations x 4 init seeds = 20 runs (M7)
        run_pairs = [(101 + ci, s) for ci in range(5) for s in range(4)]

    # Cache prepared matrices per contam_seed
    prep_cache = {}
    for c_sd in sorted(set(p[0] for p in run_pairs)):
        prep_cache[c_sd] = prepare_regime_v2(X_raw, reg, contam_seed=c_sd)

    raw_store = {
        m: {
            "ARI": [], "NMI": [], "ACC": [], "time_ms": [], "n_iter": [],
            "ARI_all": [], "NMI_all": [], "ACC_all": [],
        }
        for m in METHOD_NAMES
    }
    prop_diag = {
        "max_obj_increase": 0.0,
        "monotone_violations": 0,
        "total_runs": 0,
        "PC": [], "PE_norm": [], "weight_entropy_norm": [], "floor_active_frac": [],
        "fcm_PC": [], "fcm_PE_norm": [],
        "convergence_trace": None,
    }

    for run_idx, (c_sd, i_sd) in enumerate(run_pairs):
        X, inlier_mask, _ = prep_cache[c_sd]
        # Shared Robust-Core k-means++ seeding across ALL 11 methods (M5f)
        med, sc = compute_robust_scales(X)
        V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(i_sd))

        models = build_all_models(c, i_sd, prop_cfg)
        for m_name, mdl in models.items():
            t0 = time.perf_counter()
            mdl.fit(X, init_centers=V0)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            sc_primary = eval_metrics(y, mdl.labels_, inlier_mask)
            raw_store[m_name]["ARI"].append(sc_primary["ARI"])
            raw_store[m_name]["NMI"].append(sc_primary["NMI"])
            raw_store[m_name]["ACC"].append(sc_primary["ACC"])
            raw_store[m_name]["time_ms"].append(dt_ms)
            raw_store[m_name]["n_iter"].append(float(getattr(mdl, "n_iter_", 0)))

            if reg == "casewise_10":
                sc_all = eval_metrics(y, mdl.labels_, None)
                raw_store[m_name]["ARI_all"].append(sc_all["ARI"])
                raw_store[m_name]["NMI_all"].append(sc_all["NMI"])
                raw_store[m_name]["ACC_all"].append(sc_all["ACC"])

            if m_name == "FCM":
                prop_diag["fcm_PC"].append(mdl.pc_)
                prop_diag["fcm_PE_norm"].append(mdl.pe_norm_)
            elif m_name == "CC-AFW-EFCM":
                prop_diag["total_runs"] += 1
                prop_diag["monotone_violations"] += mdl.monotone_violations_
                if mdl.max_obj_increase_ > prop_diag["max_obj_increase"]:
                    prop_diag["max_obj_increase"] = mdl.max_obj_increase_
                prop_diag["PC"].append(mdl.pc_)
                prop_diag["PE_norm"].append(mdl.pe_norm_)
                prop_diag["weight_entropy_norm"].append(mdl.weight_entropy_norm_)
                prop_diag["floor_active_frac"].append(mdl.floor_active_frac_)
                if run_idx == 0 and ds_name in ("Wine", "WDBC", "Dermatology", "OptDigits") and reg in ("clean", "mixed_same_scale"):
                    prop_diag["convergence_trace"] = [float(v) for v in mdl.obj_history_]

    agg_out = {}
    for m_name, d_vals in raw_store.items():
        entry = {k: summarize_array(d_vals[k]) for k in ("ARI", "NMI", "ACC", "time_ms", "n_iter")}
        if reg == "casewise_10":
            for k in ("ARI_all", "NMI_all", "ACC_all"):
                entry[k] = summarize_array(d_vals[k])
        agg_out[m_name] = entry

    agg_out["_diagnostics"] = {
        "max_obj_increase": prop_diag["max_obj_increase"],
        "monotone_violations": prop_diag["monotone_violations"],
        "total_runs": prop_diag["total_runs"],
        "PC": summarize_array(prop_diag["PC"]),
        "PE_norm": summarize_array(prop_diag["PE_norm"]),
        "fcm_PC": summarize_array(prop_diag["fcm_PC"]),
        "fcm_PE_norm": summarize_array(prop_diag["fcm_PE_norm"]),
        "weight_entropy_norm": summarize_array(prop_diag["weight_entropy_norm"]),
        "floor_active_frac": summarize_array(prop_diag["floor_active_frac"]),
        "convergence_trace": prop_diag["convergence_trace"],
    }
    return reg, ds_name, agg_out


def run_internal_validity_comparison(test_datasets: dict) -> Dict:
    """
    Part 0B (M5f & M6): Equal-budget unsupervised Robust-Silhouette selection
    across all 11 test datasets under clean and mixed_same_scale (5 runs each).
    Every parameterized method searches an equal 4-point candidate grid strictly without labels.
    """
    def eval_one_ds(ds_name, X_raw, y, c, reg):
        X, mask, _ = prepare_regime_v2(X_raw, reg, contam_seed=101)
        med, sc = compute_robust_scales(X)

        grids = {
            "EWFCM": [lambda s, g=g: _bl.EWFCM(c, gamma=g, random_state=s) for g in [0.15, 0.3, 0.5, 1.0]],
            "ERFCM": [lambda s, l=l: _bl.ERFCM(c, lam_scale=l, random_state=s) for l in [0.02, 0.05, 0.10, 0.20]],
            "KFCM-G": [lambda s, k=k: _bl.KFCMG(c, kappa=k, random_state=s) for k in [0.75, 1.0, 1.5, 2.0]],
            "Win-EWFCM": [lambda s, g=g: _bl.WinEWFCM(c, gamma=g, random_state=s) for g in [0.15, 0.3, 0.5, 1.0]],
            "CellRFCM": [lambda s, cc=cc: _bl.CellRFCM(c, c_cell=cc, random_state=s) for cc in [1.5, 2.0, 2.5, 3.5]],
            "CC-AFW-EFCM": [
                lambda s, cfg=cfg: CCAFWEFCM(c, lam=cfg[0], gamma=cfg[1], kappa=cfg[2], random_state=s)
                for cfg in [(0.03, 0.25, 1.25), (0.03, 0.25, 1.50), (0.05, 0.25, 1.50), (0.05, 0.40, 1.25)]
            ],
        }
        out = {}
        for m_name, cand_fns in grids.items():
            aris = []
            for sd in range(5):
                V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(sd))
                best_sil, best_lbl = -2.0, None
                for fn in cand_fns:
                    mdl = fn(sd).fit(X, init_centers=V0)
                    sil = robust_silhouette(X, mdl.labels_)
                    if sil > best_sil:
                        best_sil, best_lbl = sil, mdl.labels_
                aris.append(adjusted_rand_score(y[mask], best_lbl[mask]))
            out[m_name] = summarize_array(aris)
        return reg, ds_name, out

    jobs = [(n, *test_datasets[n], reg) for reg in ("clean", "mixed_same_scale") for n in test_datasets]
    res_list = Parallel(n_jobs=-1)(delayed(eval_one_ds)(*j) for j in jobs)
    out = {"clean": {}, "mixed_same_scale": {}}
    for reg, ds_name, val in res_list:
        out[reg][ds_name] = val
    return out


def run_breakdown_curves(test_datasets: dict, prop_cfg: Tuple[float, float, float]) -> Dict:
    """Part 2 (M7): Contamination rate (0-30%) x Magnitude (moderate vs gross) breakdown curves."""
    bd_ds = ["Wine", "WDBC", "Dermatology", "OptDigits"]
    rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    mags = ["cellwise_mod", "cellwise_gross"]
    subset_methods = ["FCM", "EWFCM", "L1WMFCM", "Win-EWFCM", "CellRFCM", "CC-AFW-EFCM"]

    def eval_point(ds_name, mag, rate):
        X_raw, y, c = test_datasets[ds_name]
        scores = {m: [] for m in subset_methods}
        c_seeds = [101] if rate == 0.0 else [101, 102, 103, 104, 105]
        i_seeds = [0, 1]
        for c_sd in c_seeds:
            X, mask, _ = prepare_regime_v2(X_raw, mag, contam_seed=c_sd, rate=rate)
            med, sc = compute_robust_scales(X)
            for i_sd in i_seeds:
                V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(i_sd))
                all_m = build_all_models(c, i_sd, prop_cfg)
                for m_name in subset_methods:
                    mdl = all_m[m_name].fit(X, init_centers=V0)
                    scores[m_name].append(adjusted_rand_score(y[mask], mdl.labels_[mask]))
        return ds_name, mag, str(rate), {m: summarize_array(scores[m]) for m in subset_methods}

    jobs = [(ds, mag, r) for ds in bd_ds for mag in mags for r in rates]
    res_list = Parallel(n_jobs=-1)(delayed(eval_point)(*j) for j in jobs)
    out = {}
    for ds, mag, r_str, val in res_list:
        out.setdefault(mag, {}).setdefault(ds, {})[r_str] = val
    return out


def run_theorem2b_and_weight_audit(test_datasets: dict, prop_cfg: Tuple[float, float, float]) -> Dict:
    """
    Part 3 (M2 & M8):
    1. Empirically measures actual converged max_j |ln(w_j^contam / w_j^clean)| across all 11 datasets
       under cellwise_mod and cellwise_gross, alongside exact theoretical one-step bound values
       (both fixed-scale 2*eps/(gamma*M_min) and data-dependent 2*Delta_max/gamma).
    2. Computes informative-to-noise weight ratio on mixed_same_scale for fair n-normalized EWFCM,
       Win-EWFCM, and CC-AFW-EFCM, plus normalized weight entropy H(w)/ln(d).
    """
    lam_p, gam_p, kap_p = prop_cfg
    out = {"perturbation_audit": {}, "mixed_weight_recovery": {}}

    for ds_name, (X_raw, y, c) in test_datasets.items():
        X_clean, _, d_orig = prepare_regime_v2(X_raw, "clean", contam_seed=101)
        med_c, sc_c = compute_robust_scales(X_clean)
        V0_c = robust_core_kmeans_pp_init(X_clean, med_c, sc_c, c, np.random.default_rng(0))
        m_clean = CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, random_state=0).fit(X_clean, init_centers=V0_c)
        w_clean = m_clean.w_
        M_clean = m_clean.M_
        sig_clean = m_clean.sigma_

        ds_pert = {}
        for reg in ("cellwise_mod", "cellwise_gross"):
            max_log_ratios = []
            max_log_ratios_ew = []
            bound_fixed_log = []
            bound_datadep_log = []
            M_min_vals = []
            M_shift_pcts = []
            w_ent_vals = []

            ew_clean = _bl.EWFCM(c, random_state=0).fit(X_clean, init_centers=V0_c).w_

            for c_sd in [101, 102, 103, 104, 105]:
                X_cor, _, _ = prepare_regime_v2(X_raw, reg, contam_seed=c_sd, rate=0.10)
                med_k, sc_k = compute_robust_scales(X_cor)
                V0_k = robust_core_kmeans_pp_init(X_cor, med_k, sc_k, c, np.random.default_rng(0))
                m_cor = CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, random_state=0).fit(X_cor, init_centers=V0_k)
                w_cor = m_cor.w_
                M_cor = m_cor.M_
                sig_cor = m_cor.sigma_

                # Empirical converged max_j |ln(w_j^contam / w_j^clean)|
                lr = float(np.max(np.abs(np.log(np.clip(w_cor, 1e-12, 1.0) / np.clip(w_clean, 1e-12, 1.0)))))
                max_log_ratios.append(lr)
                w_ent_vals.append(m_cor.weight_entropy_norm_)

                ew_cor = _bl.EWFCM(c, random_state=0).fit(X_cor, init_centers=V0_k).w_
                lr_ew = float(np.max(np.abs(np.log(np.clip(ew_cor, 1e-12, 1.0) / np.clip(ew_clean, 1e-12, 1.0)))))
                max_log_ratios_ew.append(lr_ew)

                # Theoretical one-step bound (fixed scales vs data-dependent scales)
                M_min_c = float(np.min(M_clean))
                M_min_eff = float(np.min(np.minimum(M_clean, M_cor)))
                M_min_vals.append(M_min_c)
                M_shift_pcts.append(float(100.0 * np.mean(np.abs(M_cor - M_clean) / M_clean)))
                bound_fixed_log.append(float(2.0 * 0.10 / (gam_p * M_min_c)))

                # Compute exact sup_r |rho'_j(r) - rho_j(r)| over dense r grid for each j
                r_grid = np.linspace(0.0, 15.0, 400)[:, None]  # (400, 1)
                rho_c = (1.0 - np.exp(-(r_grid ** 2) / (2.0 * sig_clean[None, :] ** 2))) / M_clean[None, :]
                rho_k = (1.0 - np.exp(-(r_grid ** 2) / (2.0 * sig_cor[None, :] ** 2))) / M_cor[None, :]
                zeta_max = float(np.max(np.abs(rho_k - rho_c)))
                delta_max = 0.90 * zeta_max + 0.10 / M_min_eff
                bound_datadep_log.append(float(2.0 * delta_max / gam_p))

            ds_pert[reg] = {
                "emp_max_log_ratio_CC": summarize_array(max_log_ratios),
                "emp_max_ratio_CC": float(np.exp(np.mean(max_log_ratios))),
                "emp_max_log_ratio_EWFCM": summarize_array(max_log_ratios_ew),
                "theo_log_bound_fixed": float(np.mean(bound_fixed_log)),
                "theo_ratio_bound_fixed": float(np.exp(min(np.mean(bound_fixed_log), 50.0))),
                "theo_log_bound_datadep": float(np.mean(bound_datadep_log)),
                "M_min_clean": float(np.mean(M_min_vals)),
                "M_mean_rel_shift_pct": float(np.mean(M_shift_pcts)),
                "weight_entropy_norm": float(np.mean(w_ent_vals)),
            }
        out["perturbation_audit"][ds_name] = ds_pert

        # Mixed same-scale weight recovery (averaged over 5 contamination seeds)
        rec = {"EWFCM": [], "Win-EWFCM": [], "CC-AFW-EFCM": []}
        ent = {"EWFCM": [], "Win-EWFCM": [], "CC-AFW-EFCM": []}
        sum_info = {"EWFCM": [], "Win-EWFCM": [], "CC-AFW-EFCM": []}
        for c_sd in [101, 102, 103, 104, 105]:
            X_mix, _, d0 = prepare_regime_v2(X_raw, "mixed_same_scale", contam_seed=c_sd)
            med_m, sc_m = compute_robust_scales(X_mix)
            V0_m = robust_core_kmeans_pp_init(X_mix, med_m, sc_m, c, np.random.default_rng(0))
            for nm, mdl in [
                ("EWFCM", _bl.EWFCM(c, random_state=0).fit(X_mix, init_centers=V0_m)),
                ("Win-EWFCM", _bl.WinEWFCM(c, random_state=0).fit(X_mix, init_centers=V0_m)),
                ("CC-AFW-EFCM", CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, random_state=0).fit(X_mix, init_centers=V0_m)),
            ]:
                w = mdl.w_
                d_tot = len(w)
                rec[nm].append(float(np.mean(w[:d0]) / max(np.mean(w[d0:]), 1e-12)))
                sum_info[nm].append(float(np.sum(w[:d0])))
                ent[nm].append(float(-np.sum(w * np.log(np.clip(w, 1e-300, 1.0))) / np.log(d_tot)))
        out["mixed_weight_recovery"][ds_name] = {
            nm: {
                "ratio_info_to_noise": summarize_array(rec[nm]),
                "sum_w_info": summarize_array(sum_info[nm]),
                "weight_entropy_norm": summarize_array(ent[nm]),
            }
            for nm in ("EWFCM", "Win-EWFCM", "CC-AFW-EFCM")
        }
    return out


def run_ablation_and_fuzziness(test_datasets: dict, prop_cfg: Tuple[float, float, float]) -> Tuple[Dict, Dict]:
    """
    Part 4 (Minor 11 & M12):
    - Per-dataset ablation study with BOTH raw and scale-matched temperature ablation,
      across Clean, Cellwise Mod, Cellwise Gross, and Mixed Same-Scale (10 runs each).
    - Fuzziness PC/PE sweep across lambda in {0.03, 0.05, 0.08, 0.12, 0.20, 0.30}.
    """
    lam_p, gam_p, kap_p = prop_cfg
    abl_regimes = ["clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"]

    def build_abl(c, sd):
        return {
            "Full CC-AFW-EFCM": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, random_state=sd),
            "w/o Cellwise (Casewise)": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_cellwise=False, random_state=sd),
            "w/o Feature Weights": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_feature_weights=False, random_state=sd),
            "w/o Marginal Norm (raw)": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_marginal_norm=False, random_state=sd),
            "w/o Marginal Norm (matched)": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_marginal_norm=False, scale_match_ablation=True, random_state=sd),
            "w/o Robust Loss (Quad)": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_robust_loss=False, random_state=sd),
            "w/o Robust-Core Init": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, use_robust_init=False, random_state=sd),
            "Cluster-Spec Weights": CCAFWEFCM(c, lam=lam_p, gamma=gam_p, kappa=kap_p, cluster_specific_weights=True, random_state=sd),
            "FCM (Std k-means++)": _bl.FCM(c, use_robust_init=False, random_state=sd),
            "FCM (Robust-Core Init)": _bl.FCM(c, use_robust_init=True, random_state=sd),
        }

    def eval_abl_pair(ds_name, reg):
        X_raw, y, c = test_datasets[ds_name]
        pairs = [(101, s) for s in range(10)] if reg == "clean" else [(101 + ci, s) for ci in range(5) for s in range(2)]
        cache = {cs: prepare_regime_v2(X_raw, reg, contam_seed=cs) for cs in set(p[0] for p in pairs)}
        v_names = list(build_abl(c, 0).keys())
        store = {v: {"ARI": [], "NMI": []} for v in v_names}
        for cs, isd in pairs:
            X, mask, _ = cache[cs]
            for vn, mdl in build_abl(c, isd).items():
                mdl.fit(X)
                sc = eval_metrics(y, mdl.labels_, mask)
                store[vn]["ARI"].append(sc["ARI"])
                store[vn]["NMI"].append(sc["NMI"])
        return reg, ds_name, {vn: {m: summarize_array(store[vn][m]) for m in ("ARI", "NMI")} for vn in v_names}

    jobs = [(ds, reg) for reg in abl_regimes for ds in test_datasets]
    res_list = Parallel(n_jobs=-1)(delayed(eval_abl_pair)(*j) for j in jobs)
    abl_out = {reg: {} for reg in abl_regimes}
    for reg, ds, val in res_list:
        abl_out[reg][ds] = val

    # Fuzziness sweep across lambda (M12)
    fuzz_ds = ["Wine", "WDBC", "Dermatology", "OptDigits"]
    lam_sweep = [0.03, 0.05, 0.08, 0.12, 0.20, 0.30]
    fuzz_out = {}
    for ds_name in fuzz_ds:
        X_raw, y, c = test_datasets[ds_name]
        X_cl, _, _ = prepare_regime_v2(X_raw, "clean", contam_seed=101)
        X_mx, _, _ = prepare_regime_v2(X_raw, "mixed_same_scale", contam_seed=101)
        fuzz_out[ds_name] = {}
        # Reference FCM fuzziness
        fcm_cl = _bl.FCM(c, random_state=0).fit(X_cl)
        fuzz_out[ds_name]["FCM_clean"] = {"ARI": float(adjusted_rand_score(y, fcm_cl.labels_)), "PC": fcm_cl.pc_, "PE_norm": fcm_cl.pe_norm_}
        for lv in lam_sweep:
            ar_c, pc_c, pe_c = [], [], []
            ar_m, pc_m, pe_m = [], [], []
            for sd in range(5):
                mc = CCAFWEFCM(c, lam=lv, gamma=gam_p, kappa=kap_p, random_state=sd).fit(X_cl)
                ar_c.append(adjusted_rand_score(y, mc.labels_)); pc_c.append(mc.pc_); pe_c.append(mc.pe_norm_)
                mm = CCAFWEFCM(c, lam=lv, gamma=gam_p, kappa=kap_p, random_state=sd).fit(X_mx)
                ar_m.append(adjusted_rand_score(y, mm.labels_)); pc_m.append(mm.pc_); pe_m.append(mm.pe_norm_)
            fuzz_out[ds_name][str(lv)] = {
                "clean_ARI": float(np.mean(ar_c)), "clean_PC": float(np.mean(pc_c)), "clean_PE": float(np.mean(pe_c)),
                "mixed_ARI": float(np.mean(ar_m)), "mixed_PC": float(np.mean(pc_m)), "mixed_PE": float(np.mean(pe_m)),
            }
    return abl_out, fuzz_out


def run_extended_sensitivity(test_datasets: dict, prop_cfg: Tuple[float, float, float]) -> Dict:
    """
    Part 5 (M1, M6, Minor 15):
    - Extended kappa sweep {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0} logging ARI + floor_active_frac!
    - lambda, gamma, delta_M, and core_quantile sweeps (5 contam seeds x 2 init seeds = 10 runs).
    """
    lam_p, gam_p, kap_p = prop_cfg
    sens_ds = ["Wine", "WDBC", "Dermatology", "OptDigits"]
    lam_grid = [0.005, 0.01, 0.03, 0.05, 0.08, 0.12, 0.20]
    gam_grid = [0.05, 0.10, 0.15, 0.25, 0.40, 0.70, 1.00]
    kap_grid = [0.50, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00, 10.0]
    dm_grid = [0.005, 0.01, 0.05, 0.10]
    cq_grid = [0.75, 0.85, 0.95, 1.00]

    def sweep_one(ds_name, param, val):
        X_raw, y, c = test_datasets[ds_name]
        aris, floors = [], []
        for cs in [101, 102, 103, 104, 105]:
            X, mask, _ = prepare_regime_v2(X_raw, "mixed_same_scale", contam_seed=cs)
            for isd in [0, 1]:
                kw = {"lam": lam_p, "gamma": gam_p, "kappa": kap_p, "delta_M": 0.05, "core_quantile": 0.85, "random_state": isd}
                kw[param] = val
                mdl = CCAFWEFCM(c, **kw).fit(X)
                aris.append(adjusted_rand_score(y[mask], mdl.labels_[mask]))
                floors.append(mdl.floor_active_frac_)
        return param, ds_name, str(val), {"ARI": summarize_array(aris), "floor_active_frac": float(np.mean(floors))}

    jobs = []
    for ds in sens_ds:
        for v in lam_grid: jobs.append((ds, "lam", v))
        for v in gam_grid: jobs.append((ds, "gamma", v))
        for v in kap_grid: jobs.append((ds, "kappa", v))
        for v in dm_grid: jobs.append((ds, "delta_M", v))
        for v in cq_grid: jobs.append((ds, "core_quantile", v))

    res_list = Parallel(n_jobs=-1)(delayed(sweep_one)(*j) for j in jobs)
    out = {}
    for p, ds, v_str, val in res_list:
        out.setdefault(p, {}).setdefault(ds, {})[v_str] = val
    return out


def run_scaling_benchmarks(prop_cfg: Tuple[float, float, float]) -> Dict:
    """Part 6 (Minor 7): Wall-clock scaling in n (fixed d=30, c=5) and d (fixed n=500, c=5)."""
    lam_p, gam_p, kap_p = prop_cfg
    out = {"scale_n": {}, "scale_d": {}}
    rng = np.random.default_rng(999)

    def bench_pair(n_val, d_val):
        c_val = 5
        y_s = np.repeat(np.arange(c_val), n_val // c_val)
        n_actual = len(y_s)
        centers = rng.uniform(-2.0, 2.0, size=(c_val, d_val))
        X = centers[y_s] + rng.normal(0.0, 0.8, size=(n_actual, d_val))
        med, sc = compute_robust_scales(X)
        V0 = robust_core_kmeans_pp_init(X, med, sc, c_val, np.random.default_rng(0))
        res = {}
        for nm, mdl in [
            ("FCM", _bl.FCM(c_val, random_state=0)),
            ("EWFCM", _bl.EWFCM(c_val, random_state=0)),
            ("L1WMFCM", _bl.L1WMFCM(c_val, random_state=0)),
            ("Win-EWFCM", _bl.WinEWFCM(c_val, random_state=0)),
            ("CellRFCM", _bl.CellRFCM(c_val, random_state=0)),
            ("CC-AFW-EFCM", CCAFWEFCM(c_val, lam=lam_p, gamma=gam_p, kappa=kap_p, random_state=0)),
        ]:
            t0 = time.perf_counter()
            mdl.fit(X, init_centers=V0)
            res[nm] = {"time_ms": float((time.perf_counter() - t0) * 1000.0), "n_iter": int(mdl.n_iter_)}
        return res

    for nv in [250, 500, 1000, 2000, 4000]:
        out["scale_n"][str(nv)] = bench_pair(nv, 30)
    for dv in [10, 30, 60, 120, 250]:
        out["scale_d"][str(dv)] = bench_pair(500, dv)
    return out


def main():
    t_start = time.perf_counter()
    with open(DATA_DIR / "datasets_summary_v2.json", "r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    test_meta = [m for m in ds_meta if m["role"] == "test"]
    test_datasets = {}
    for meta in test_meta:
        arr = np.load(DATA_DIR / f"{meta['name']}.npz")
        test_datasets[meta["name"]] = (arr["X"], arr["y"], int(meta["c"]))

    print("=== PART 0: ZERO-LEAKAGE HELD-OUT CALIBRATION (Iris, Seeds, SynthCal50) ===", flush=True)
    cal_res = run_heldout_calibration()
    sel = cal_res["selected_defaults"]
    prop_cfg = (sel["lam"], sel["gamma"], sel["kappa"])
    print(f"  Selected universal defaults from held-out calibration: lam={sel['lam']}, gamma={sel['gamma']}, kappa={sel['kappa']} (Cal ARI={cal_res['best_cal_ARI']:.3f})", flush=True)

    print(f"\n=== PART 1: MAIN BENCHMARK ({len(test_datasets)} Test Datasets x 5 Regimes x {len(METHOD_NAMES)} Methods x 20 Runs) ===", flush=True)
    regimes = ["clean", "cellwise_mod", "cellwise_gross", "casewise_10", "mixed_same_scale"]
    jobs = [(ds, *test_datasets[ds], reg, prop_cfg) for reg in regimes for ds in test_datasets]
    par_results = Parallel(n_jobs=-1)(delayed(_run_one_dataset_regime)(*j) for j in jobs)

    main_results = {reg: {} for reg in regimes}
    convergence_traces = {}
    global_max_inc = 0.0
    total_viols = 0
    total_prop_runs = 0
    for reg, ds_name, agg in par_results:
        diag = agg.pop("_diagnostics")
        main_results[reg][ds_name] = agg
        main_results[reg][ds_name]["_diag"] = {k: v for k, v in diag.items() if k != "convergence_trace"}
        if diag["convergence_trace"] is not None:
            convergence_traces[f"{ds_name}_{reg}"] = diag["convergence_trace"]
        global_max_inc = max(global_max_inc, diag["max_obj_increase"])
        total_viols += diag["monotone_violations"]
        total_prop_runs += diag["total_runs"]

    # Print clean summary per regime
    for reg in regimes:
        avgs = {
            m: float(np.mean([main_results[reg][ds][m]["ARI"]["mean"] for ds in test_datasets]))
            for m in METHOD_NAMES
        }
        s = " | ".join([f"{m}:{v:.3f}" for m, v in sorted(avgs.items(), key=lambda x: -x[1])])
        print(f"  [{reg:16s}] Mean ARI -> {s}", flush=True)
    print(f"  [THEOREM 1 AUDIT] Runs={total_prop_runs}, Violations(>1e-12)={total_viols}, MaxFloatIncrease={global_max_inc:.3e}", flush=True)

    print("\n=== PART 0B: EQUAL-BUDGET UNSUPERVISED INTERNAL-VALIDITY TUNING ===", flush=True)
    iv_res = run_internal_validity_comparison(test_datasets)
    for reg in ("clean", "mixed_same_scale"):
        ms = list(iv_res[reg][next(iter(test_datasets))].keys())
        s = " | ".join([f"{m}:{np.mean([iv_res[reg][d][m]['mean'] for d in test_datasets]):.3f}" for m in ms])
        print(f"  [Unsup-Tuned {reg:16s}] Mean ARI -> {s}", flush=True)

    print("\n=== PART 2: BREAKDOWN CURVES (0-30% Rate x Moderate/Gross Magnitude) ===", flush=True)
    bd_res = run_breakdown_curves(test_datasets, prop_cfg)
    print("  Breakdown curves complete.", flush=True)

    print("\n=== PART 3: THEOREM 2(b) EMPIRICAL PERTURBATION vs ONE-STEP BOUND ===", flush=True)
    t2b_res = run_theorem2b_and_weight_audit(test_datasets, prop_cfg)
    emp_lr_gross = [t2b_res["perturbation_audit"][d]["cellwise_gross"]["emp_max_log_ratio_CC"]["mean"] for d in test_datasets]
    emp_lr_ew = [t2b_res["perturbation_audit"][d]["cellwise_gross"]["emp_max_log_ratio_EWFCM"]["mean"] for d in test_datasets]
    print(f"  Converged max|ln(w'/w)| (cellwise_gross): CC-AFW-EFCM={np.mean(emp_lr_gross):.3f} vs EWFCM={np.mean(emp_lr_ew):.3f}", flush=True)

    print("\n=== PART 4: SCALE-MATCHED ABLATION STUDY & FUZZINESS SWEEP ===", flush=True)
    abl_res, fuzz_res = run_ablation_and_fuzziness(test_datasets, prop_cfg)
    for reg in ("clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"):
        vs = list(abl_res[reg][next(iter(test_datasets))].keys())
        s = " | ".join([f"{v[:14]}:{np.mean([abl_res[reg][d][v]['ARI']['mean'] for d in test_datasets]):.3f}" for v in vs])
        print(f"  [Ablation {reg:16s}] -> {s}", flush=True)

    print("\n=== PART 5: EXTENDED SENSITIVITY (kappa up to 10 + floor frac, lambda, gamma, delta_M, core_q) ===", flush=True)
    sens_res = run_extended_sensitivity(test_datasets, prop_cfg)
    print("  Sensitivity sweeps complete.", flush=True)

    print("\n=== PART 6: RUNTIME SCALING CURVES (n and d) ===", flush=True)
    scale_res = run_scaling_benchmarks(prop_cfg)
    print("  Scaling benchmarks complete.", flush=True)

    logs_v2 = {
        "metadata": {
            "n_test_datasets": len(test_datasets),
            "test_dataset_names": list(test_datasets.keys()),
            "regimes": regimes,
            "methods": METHOD_NAMES,
            "n_runs_per_scenario": 20,
            "contamination_seeds": [101, 102, 103, 104, 105],
            "init_seeds_per_contam": 4,
            "selected_defaults": sel,
            "delta_M": 0.05,
            "core_quantile": 0.85,
            "theorem1_total_runs": total_prop_runs,
            "theorem1_monotone_violations_1e12": total_viols,
            "theorem1_max_obj_increase": global_max_inc,
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "total_wall_time_sec": float(time.perf_counter() - t_start),
        },
        "datasets_summary": ds_meta,
        "heldout_calibration": cal_res,
        "main_results": main_results,
        "internal_validity_tuned": iv_res,
        "breakdown_curves": bd_res,
        "theorem2b_weight_audit": t2b_res,
        "ablation_results": abl_res,
        "fuzziness_sweep": fuzz_res,
        "sensitivity_results": sens_res,
        "convergence_traces": convergence_traces,
        "scaling_benchmarks": scale_res,
    }

    out_path = RESULTS_DIR / "experiment_logs_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(logs_v2, f, indent=2)
    print(f"\n=== REVISION R2 PIPELINE COMPLETE in {logs_v2['metadata']['total_wall_time_sec']:.2f}s ===", flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
