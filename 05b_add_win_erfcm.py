"""
05b_add_win_erfcm.py (Round 2 Minor Revision — Blocker 3 Control)
Runs the exact Win-ERFCM baseline (MAD +/-3.5 winsorization + MAD-calibrated ERFCM)
using the identical cached datasets, contamination realizations, and Robust-Core
k-means++ initial prototypes as 05_run_experiments_v2.py, and merges its outputs
into results/experiment_logs_v2.json for:
  1. Main Benchmark (11 test datasets x 5 regimes x 20 runs)
  2. Equal-budget Unsupervised Robust-Silhouette Tuning (Clean & Mixed)
  3. Breakdown Curves (4 datasets x 2 magnitudes x 5 contamination rates)
"""

import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
LOGS_PATH = RESULTS_DIR / "experiment_logs_v2.json"

sys.path.insert(0, str(BASE_DIR))
_pm = import_module("03_proposed_method")
_bl = import_module("04_baselines")
_exp = import_module("05_run_experiments_v2")

compute_robust_scales = _pm.compute_robust_scales
robust_core_kmeans_pp_init = _pm.robust_core_kmeans_pp_init
prepare_regime_v2 = _exp.prepare_regime_v2
eval_metrics = _exp.eval_metrics
robust_silhouette = _exp.robust_silhouette
summarize_array = _exp.summarize_array


def load_test_datasets(names):
    out = {}
    for name in names:
        arr = np.load(DATA_DIR / f"{name}.npz")
        X, y = arr["X"], arr["y"]
        out[name] = (X, y, int(len(np.unique(y))))
    return out


def run_main_pair(ds_name, X_raw, y, c, reg):
    if reg == "clean":
        run_pairs = [(101, s) for s in range(20)]
    else:
        run_pairs = [(101 + ci, s) for ci in range(5) for s in range(4)]

    prep_cache = {}
    for c_sd in sorted(set(p[0] for p in run_pairs)):
        prep_cache[c_sd] = prepare_regime_v2(X_raw, reg, contam_seed=c_sd)

    store = {"ARI": [], "NMI": [], "ACC": [], "time_ms": [], "n_iter": [], "ARI_all": [], "NMI_all": [], "ACC_all": []}
    for c_sd, i_sd in run_pairs:
        X, inlier_mask, _ = prep_cache[c_sd]
        med, sc = compute_robust_scales(X)
        V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(i_sd))

        mdl = _bl.WinERFCM(c, lam_scale=0.05, clip_k=3.5, random_state=i_sd)
        t0 = time.perf_counter()
        mdl.fit(X, init_centers=V0)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        sc_p = eval_metrics(y, mdl.labels_, inlier_mask)
        store["ARI"].append(sc_p["ARI"])
        store["NMI"].append(sc_p["NMI"])
        store["ACC"].append(sc_p["ACC"])
        store["time_ms"].append(dt_ms)
        store["n_iter"].append(float(mdl.n_iter_))

        if reg == "casewise_10":
            sc_a = eval_metrics(y, mdl.labels_, None)
            store["ARI_all"].append(sc_a["ARI"])
            store["NMI_all"].append(sc_a["NMI"])
            store["ACC_all"].append(sc_a["ACC"])

    entry = {k: summarize_array(store[k]) for k in ("ARI", "NMI", "ACC", "time_ms", "n_iter")}
    if reg == "casewise_10":
        for k in ("ARI_all", "NMI_all", "ACC_all"):
            entry[k] = summarize_array(store[k])
    return reg, ds_name, entry


def run_internal_pair(ds_name, X_raw, y, c, reg):
    X, mask, _ = prepare_regime_v2(X_raw, reg, contam_seed=101)
    med, sc = compute_robust_scales(X)
    cands = [lambda s, l=l: _bl.WinERFCM(c, lam_scale=l, clip_k=3.5, random_state=s) for l in [0.02, 0.05, 0.10, 0.20]]
    aris = []
    for sd in range(5):
        V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(sd))
        best_sil, best_lbl = -2.0, None
        for fn in cands:
            mdl = fn(sd).fit(X, init_centers=V0)
            sil = robust_silhouette(X, mdl.labels_)
            if sil > best_sil:
                best_sil, best_lbl = sil, mdl.labels_
        aris.append(adjusted_rand_score(y[mask], best_lbl[mask]))
    return reg, ds_name, summarize_array(aris)


def run_breakdown_pt(ds_name, X_raw, y, c, mag, rate):
    c_seeds = [101] if rate == 0.0 else [101, 102, 103, 104, 105]
    i_seeds = [0, 1]
    aris = []
    for c_sd in c_seeds:
        X, mask, _ = prepare_regime_v2(X_raw, mag, contam_seed=c_sd, rate=rate)
        med, sc = compute_robust_scales(X)
        for i_sd in i_seeds:
            V0 = robust_core_kmeans_pp_init(X, med, sc, c, np.random.default_rng(i_sd))
            mdl = _bl.WinERFCM(c, lam_scale=0.05, clip_k=3.5, random_state=i_sd).fit(X, init_centers=V0)
            aris.append(adjusted_rand_score(y[mask], mdl.labels_[mask]))
    return mag, ds_name, str(rate), summarize_array(aris)


def main():
    t0 = time.perf_counter()
    logs = json.loads(LOGS_PATH.read_text(encoding="utf-8"))
    ds_names = logs["metadata"]["test_dataset_names"]
    regimes = logs["metadata"]["regimes"]
    test_ds = load_test_datasets(ds_names)

    # 1. Main Benchmark (55 dataset x regime jobs)
    main_jobs = [(ds, *test_ds[ds], reg) for reg in regimes for ds in ds_names]
    main_res = Parallel(n_jobs=-1)(delayed(run_main_pair)(*j) for j in main_jobs)
    for reg, ds, val in main_res:
        logs["main_results"][reg][ds]["Win-ERFCM"] = val

    # 2. Internal validity tuned (22 jobs)
    iv_jobs = [(ds, *test_ds[ds], reg) for reg in ("clean", "mixed_same_scale") for ds in ds_names]
    iv_res = Parallel(n_jobs=-1)(delayed(run_internal_pair)(*j) for j in iv_jobs)
    for reg, ds, val in iv_res:
        logs["internal_validity_tuned"][reg][ds]["Win-ERFCM"] = val

    # 3. Breakdown curves (40 jobs)
    bd_ds = ["Wine", "WDBC", "Dermatology", "OptDigits"]
    rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    bd_jobs = [(ds, *test_ds[ds], mag, r) for ds in bd_ds for mag in ("cellwise_mod", "cellwise_gross") for r in rates]
    bd_res = Parallel(n_jobs=-1)(delayed(run_breakdown_pt)(*j) for j in bd_jobs)
    for mag, ds, r_str, val in bd_res:
        logs["breakdown_curves"][mag][ds][r_str]["Win-ERFCM"] = val

    # Insert Win-ERFCM cleanly right after Win-EWFCM in metadata.methods
    methods = [m for m in logs["metadata"]["methods"] if m != "Win-ERFCM"]
    idx = methods.index("Win-EWFCM") + 1
    methods.insert(idx, "Win-ERFCM")
    logs["metadata"]["methods"] = methods

    LOGS_PATH.write_text(json.dumps(logs, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(f"Win-ERFCM added cleanly across all benchmarks in {dt:.1f}s! Methods ({len(methods)}): {methods}")
    for reg in regimes:
        m_ari = float(np.mean([logs["main_results"][reg][ds]["Win-ERFCM"]["ARI"]["mean"] for ds in ds_names]))
        print(f"  Win-ERFCM {reg:18s}: Mean ARI = {m_ari:.3f}")
    cw_all = float(np.mean([logs["main_results"]["casewise_10"][ds]["Win-ERFCM"]["ARI_all"]["mean"] for ds in ds_names]))
    ov_ari = float(np.mean([logs["main_results"][reg][ds]["Win-ERFCM"]["ARI"]["mean"] for reg in regimes for ds in ds_names]))
    ov_nmi = float(np.mean([logs["main_results"][reg][ds]["Win-ERFCM"]["NMI"]["mean"] for reg in regimes for ds in ds_names]))
    ov_acc = float(np.mean([logs["main_results"][reg][ds]["Win-ERFCM"]["ACC"]["mean"] for reg in regimes for ds in ds_names]))
    print(f"  Win-ERFCM casewise_all      : Mean ARI = {cw_all:.3f}")
    print(f"  Win-ERFCM OVERALL (5 reg)   : ARI={ov_ari:.3f}, NMI={ov_nmi:.3f}, ACC={ov_acc:.3f}")
    for reg in ("clean", "mixed_same_scale"):
        iv_m = float(np.mean([logs["internal_validity_tuned"][reg][ds]["Win-ERFCM"]["mean"] for ds in ds_names]))
        print(f"  Win-ERFCM Unsup-Tuned {reg:16s}: Mean ARI = {iv_m:.3f}")


if __name__ == "__main__":
    main()
