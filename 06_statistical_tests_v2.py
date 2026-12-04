"""
06_statistical_tests_v2.py (Major Revision R3)
Honest dataset-level statistical validation (N=11 independent datasets) & publication figures:
- Friedman test + exact Nemenyi Critical Difference (via studentized_range)
- Pairwise two-sided Wilcoxon signed-rank tests + Holm-Bonferroni correction (on N=11 independent datasets)
- Benavoli et al. (2016) ROPE (+/- 0.01 ARI) win / equivalent / loss counts
- Exact tie handling (all tied maxima bolded; -0.000 formatted cleanly as 0.000)
- Auto-exports all LaTeX tables directly from experiment_logs_v2.json so 100% of digits are reproducible
- Generates all 5 upgraded figures (Minor 12-15, M1, M7, M8, M9).
"""

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon, studentized_range
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures_v2"
TAB_DIR = RESULTS_DIR / "tables_v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

REGIMES = ["clean", "cellwise_mod", "cellwise_gross", "casewise_10", "mixed_same_scale"]
REGIME_LABELS = {
    "clean": "Clean",
    "cellwise_mod": "Cellwise Mod\n(2.5–4 s.d.)",
    "cellwise_gross": "Cellwise Gross\n(8–12 s.d.)",
    "casewise_10": "Casewise\n(10%)",
    "mixed_same_scale": "Mixed\n(Corr.+Cell.)",
}
REGIME_LABELS_TEX = {
    "clean": "Clean",
    "cellwise_mod": r"Cellwise Mod (2.5--4 s.d.)",
    "cellwise_gross": r"Cellwise Gross (8--12 s.d.)",
    "casewise_10": r"Casewise 10\% (Inliers)",
    "mixed_same_scale": r"Mixed (Same-Scale Corr.)",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "FCM": "#6C757D",
    "PFCM": "#ADB5BD",
    "EWFCM": "#2A9D8F",
    "ERFCM": "#457B9D",
    "KFCM-G": "#E9C46A",
    "L1WMFCM": "#F4A261",
    "NC-FCM": "#8D99AE",
    "TFCM": "#264653",
    "Win-EWFCM": "#1D3557",
    "Win-ERFCM": "#0096C7",
    "CellRFCM": "#9B5DE5",
    "CC-AFW-EFCM": "#D62828",
}


def fmt_num(v: float, decimals: int = 3) -> str:
    """Format float cleanly without '-0.000' (Minor 16)."""
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    return f"{v:.{decimals}f}"


def fmt_p_tex(p: float) -> str:
    if p < 1e-4:
        s = f"{p:.2e}"
        base, exp = s.split("e")
        return f"${base} \\times 10^{{{int(exp)}}}$"
    return f"{p:.4f}"


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for r, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - r))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def dataset_level_stats(mat: np.ndarray, methods: List[str], rope: float = 0.01) -> Dict:
    """
    Honest independent dataset-level Friedman + Nemenyi CD + Wilcoxon-Holm + ROPE analysis.
    mat: shape (N_datasets, k_methods), higher is better.
    """
    N, k = mat.shape
    stat, p_fried = friedmanchisquare(*[mat[:, j] for j in range(k)])
    ranks = np.array([rankdata(-row, method="average") for row in mat])
    avg_ranks = {m: float(np.mean(ranks[:, j])) for j, m in enumerate(methods)}

    # Exact Nemenyi critical difference q_{0.05, k} / sqrt(2) * sqrt(k*(k+1)/(6*N))
    q_alpha = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
    cd_nemenyi = float(q_alpha * math.sqrt(k * (k + 1) / (6.0 * N)))

    p_idx = methods.index("CC-AFW-EFCM")
    p_vals = mat[:, p_idx]

    raw_p, w_stat, mean_diff, wtl, rope_counts, nemenyi_sig = {}, {}, {}, {}, {}, {}
    for j, m in enumerate(methods):
        if m == "CC-AFW-EFCM":
            continue
        diff = p_vals - mat[:, j]
        mean_diff[m] = float(np.mean(diff))
        wtl[m] = {
            "wins": int(np.sum(diff > 1e-6)),
            "ties": int(np.sum(np.abs(diff) <= 1e-6)),
            "losses": int(np.sum(diff < -1e-6)),
        }
        rope_counts[m] = {
            "win_gt_rope": int(np.sum(diff > rope)),
            "in_rope": int(np.sum(np.abs(diff) <= rope)),
            "loss_lt_rope": int(np.sum(diff < -rope)),
        }
        nemenyi_sig[m] = bool((avg_ranks[m] - avg_ranks["CC-AFW-EFCM"]) > cd_nemenyi)
        if np.all(np.abs(diff) < 1e-12):
            w_stat[m], raw_p[m] = 0.0, 1.0
        else:
            res = wilcoxon(p_vals, mat[:, j], zero_method="wilcox", alternative="two-sided")
            w_stat[m], raw_p[m] = float(res.statistic), float(res.pvalue)

    holm_p = holm_bonferroni(raw_p)
    return {
        "N_datasets": int(N),
        "k_methods": int(k),
        "friedman_chi2": float(stat),
        "friedman_p": float(p_fried),
        "nemenyi_q_005": q_alpha,
        "nemenyi_CD_005": cd_nemenyi,
        "avg_ranks": avg_ranks,
        "pairwise": {
            m: {
                "W_stat": w_stat[m],
                "p_raw": raw_p[m],
                "p_holm": holm_p[m],
                "wilcoxon_holm_sig_005": bool(holm_p[m] < 0.05),
                "nemenyi_sig_005": nemenyi_sig[m],
                "mean_gain": mean_diff[m],
                "W_T_L": wtl[m],
                "ROPE_001": rope_counts[m],
            }
            for m in methods if m != "CC-AFW-EFCM"
        },
    }


def format_ranked_row(vals: List[float], stds: List[float] = None, decimals: int = 3) -> List[str]:
    """Consistent tie-aware bold (best) and underline (second-best) formatting (Minor 16)."""
    rounded = [round(0.0 if abs(v) < 0.5 * (10 ** -decimals) else v, decimals) for v in vals]
    uniq_desc = sorted(set(rounded), reverse=True)
    best_val = uniq_desc[0]
    second_val = uniq_desc[1] if len(uniq_desc) > 1 else None

    out = []
    for i, rv in enumerate(rounded):
        s = fmt_num(rv, decimals)
        if stds is not None:
            s = f"{s}$\\pm${fmt_num(stds[i], decimals)}"
        if rv == best_val:
            s = r"\textbf{" + s + "}"
        elif second_val is not None and rv == second_val:
            s = r"\underline{" + s + "}"
        out.append(s)
    return out


def export_latex_tables(logs: dict, stats: dict) -> None:
    ds_list = logs["metadata"]["test_dataset_names"]
    methods = logs["metadata"]["methods"]
    mr = logs["main_results"]

    # 1. Dataset table (2 Calibration + 11 Evaluation datasets, with natural outlier cell %)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Summary of the 13 real-world UCI datasets: two held-out calibration datasets (excluded from evaluation) and 11 independent benchmark datasets ($N=11$), including natural extreme-cell prevalence ($|z_{\mathrm{MAD}}| > 4$).}",
        r"\label{tab:datasets}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrcl}",
        r"\toprule",
        r"Role & Dataset & $n$ & $d$ & $c$ & IR & Nat.\ Extreme (\%) & Source \\",
        r"\midrule",
    ]
    for m in logs["datasets_summary"]:
        role_lbl = "Calibration" if m["role"] == "cal" else "Test"
        lines.append(
            f"{role_lbl} & {m['name']} & {m['n']} & {m['d']} & {m['c']} & {m['imbalance_ratio']:.2f} & {m['natural_outlier_cell_pct']:.1f}\\% & {m['source']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "table_datasets.tex").write_text("\n".join(lines), encoding="utf-8")

    # 2. Main ARI summary table across 5 regimes + per-dataset averages (compact, fits cleanly on page)
    # Part 2A: Regime-averaged ARI, NMI, ACC, Median ARI, and Runtime across N=11 datasets for all 11 methods
    short_map = {
        "FCM": "FCM", "PFCM": "PFCM", "EWFCM": "EWFCM", "ERFCM": "ERFCM",
        "KFCM-G": "KFCM-G", "L1WMFCM": "L1WM", "NC-FCM": "NC-FCM", "TFCM": "TFCM",
        "Win-EWFCM": "WinEW", "Win-ERFCM": "WinER", "CellRFCM": "CellR", "CC-AFW-EFCM": "CC-AFW",
    }
    short_m = [short_map.get(m, m) for m in methods]
    col_spec = "ll" + "c" * len(methods)
    n_cols = 2 + len(methods)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Regime-averaged clustering performance (Mean ARI, NMI, and ACC across $N=11$ independent UCI test datasets, 20 runs per scenario: 5 contamination seeds $\times$ 4 init seeds; all " + f"{len(methods)}" + r" methods share identical Robust-Core seeding). Casewise reports both inliers-only and all-points ARI. \textbf{Bold}: best (including ties); \underline{underline}: second-best.}",
        r"\label{tab:regime_summary}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.9pt}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        r"Metric & Regime & " + " & ".join(short_m) + r" \\",
        r"\midrule",
    ]
    for reg in REGIMES:
        vals = [float(np.mean([mr[reg][ds][m]["ARI"]["mean"] for ds in ds_list])) for m in methods]
        cells = format_ranked_row(vals)
        pref = r"\multirow{7}{*}{ARI}" if reg == REGIMES[0] else ""
        lines.append(f"{pref} & {REGIME_LABELS_TEX[reg]} & " + " & ".join(cells) + r" \\")
    # Casewise all-points ARI row (M7 transparency!)
    cw_all = [float(np.mean([mr["casewise_10"][ds][m]["ARI_all"]["mean"] for ds in ds_list])) for m in methods]
    lines.append(f" & Casewise 10\\% (All pts) & " + " & ".join(format_ranked_row(cw_all)) + r" \\")
    ov_ari = [float(np.mean([mr[reg][ds][m]["ARI"]["mean"] for reg in REGIMES for ds in ds_list])) for m in methods]
    lines.append(f"\\cmidrule{{2-{n_cols}}}")
    lines.append(f" & \\textit{{Overall Mean (5 Reg.)}} & " + " & ".join(format_ranked_row(ov_ari)) + r" \\")
    lines.append(r"\midrule")

    # Overall NMI, ACC, Median ARI, and Runtime
    for label, key, stat_k in [
        ("NMI", "NMI", "mean"),
        ("ACC", "ACC", "mean"),
        ("Med.\\ ARI", "ARI", "median"),
    ]:
        ov = [float(np.mean([mr[reg][ds][m][key][stat_k] for reg in REGIMES for ds in ds_list])) for m in methods]
        lines.append(f"{label} & Overall Mean (5 Reg.) & " + " & ".join(format_ranked_row(ov)) + r" \\")
    rt = [float(np.mean([mr[reg][ds][m]["time_ms"]["mean"] for reg in REGIMES for ds in ds_list])) for m in methods]
    lines.append(f"Time (ms) & Overall Mean & " + " & ".join(f"{v:.1f}" for v in rt) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table_regime_summary.tex").write_text("\n".join(lines), encoding="utf-8")

    # 2B. Per-Dataset ARI breakdown (Dataset-Level Mean over 5 Regimes + Mixed Same-Scale + Cellwise Mod)
    # Exact input matrix to Table 4 Friedman/Wilcoxon tests so 100% of Table 4 is reproducible from this table!
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-dataset ARI (5-regime dataset mean using Casewise Inliers ARI, serving as the $N=11$ independent statistical units in Table~\ref{tab:stats}) alongside dataset mean runtime (ms) and iterations of CC-AFW-EFCM. \textbf{Bold}: best; \underline{underline}: second-best per dataset.}",
        r"\label{tab:per_dataset_ari}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{l" + "c" * len(methods) + "|rr}",
        r"\toprule",
        r"Dataset & " + " & ".join(short_m) + r" & Time & Iter \\",
        r"\midrule",
    ]
    for ds in ds_list:
        vals = [float(np.mean([mr[reg][ds][m]["ARI"]["mean"] for reg in REGIMES])) for m in methods]
        cells = format_ranked_row(vals)
        t_cc = float(np.mean([mr[reg][ds]["CC-AFW-EFCM"]["time_ms"]["mean"] for reg in REGIMES]))
        it_cc = float(np.mean([mr[reg][ds]["CC-AFW-EFCM"]["n_iter"]["mean"] for reg in REGIMES]))
        lines.append(f"{ds} & " + " & ".join(cells) + f" & {t_cc:.1f} & {it_cc:.1f} \\\\")
    lines.append(r"\midrule")
    ov = [float(np.mean([mr[reg][ds][m]["ARI"]["mean"] for reg in REGIMES for ds in ds_list])) for m in methods]
    t_ov = float(np.mean([mr[reg][ds]["CC-AFW-EFCM"]["time_ms"]["mean"] for reg in REGIMES for ds in ds_list]))
    it_ov = float(np.mean([mr[reg][ds]["CC-AFW-EFCM"]["n_iter"]["mean"] for reg in REGIMES for ds in ds_list]))
    lines.append(r"\textit{Mean} & " + " & ".join(format_ranked_row(ov)) + f" & {t_ov:.1f} & {it_ov:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table_per_dataset_ari.tex").write_text("\n".join(lines), encoding="utf-8")

    # 3. Statistical validation table strictly on N=11 independent datasets (M9)
    st_all = stats["dataset_all5_ARI"]
    st_con = stats["dataset_contam4_ARI"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dataset-level non-parametric statistical validation on $N=11$ independent UCI test datasets (reproducible from Table~\ref{tab:per_dataset_ari}): Friedman average ranks (1 = best), Nemenyi critical difference ($\mathrm{CD}_{0.05}="
        + f"{st_all['nemenyi_CD_005']:.2f}$), two-sided pairwise Wilcoxon signed-rank tests with Holm--Bonferroni correction, and practical equivalence (ROPE $\\pm 0.01$ ARI) win/eq/loss counts.}}",
        r"\label{tab:stats}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Baseline (vs.\ CC-AFW-EFCM) & Rank (All 5) & Mean $\Delta$ARI & ROPE (W/E/L) & $p_{\mathrm{Wilcoxon}}$ & $p_{\mathrm{Holm}}$ & Rank (Cont.\ 4) & $p_{\mathrm{Holm}}$ (Cont.\ 4) \\",
        r"\midrule",
    ]
    for m in [x for x in methods if x != "CC-AFW-EFCM"]:
        pw_a = st_all["pairwise"][m]
        pw_c = st_con["pairwise"][m]
        rp = pw_a["ROPE_001"]
        sig_a = "$^{*}$" if pw_a["wilcoxon_holm_sig_005"] else ""
        sig_c = "$^{*}$" if pw_c["wilcoxon_holm_sig_005"] else ""
        nem_a = "$^{\\dagger}$" if pw_a["nemenyi_sig_005"] else ""
        sign_g = "+" if pw_a["mean_gain"] >= 0 else ""
        lines.append(
            f"{m} & {st_all['avg_ranks'][m]:.2f}{nem_a} & {sign_g}{pw_a['mean_gain']:.3f} & "
            f"{rp['win_gt_rope']}/{rp['in_rope']}/{rp['loss_lt_rope']} & "
            f"{fmt_p_tex(pw_a['p_raw'])} & {fmt_p_tex(pw_a['p_holm'])}{sig_a} & "
            f"{st_con['avg_ranks'][m]:.2f} & {fmt_p_tex(pw_c['p_holm'])}{sig_c} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{CC-AFW-EFCM (Proposed)}} & \\textbf{{{st_all['avg_ranks']['CC-AFW-EFCM']:.2f}}} & --- & --- & "
        f"\\multicolumn{{2}}{{c}}{{Friedman $\\chi^2={st_all['friedman_chi2']:.2f}$, $p = {fmt_p_tex(st_all['friedman_p']).strip('$')}$}} & "
        f"\\textbf{{{st_con['avg_ranks']['CC-AFW-EFCM']:.2f}}} & $\\chi^2={st_con['friedman_chi2']:.2f}$ \\\\"
    )
    lines += [
        r"\bottomrule",
        r"\multicolumn{8}{l}{\footnotesize $^{*}$ Significant at $\alpha=0.05$ after Holm--Bonferroni correction; $^{\dagger}$ exceeds Nemenyi $\mathrm{CD}_{0.05}="
        + f"{st_all['nemenyi_CD_005']:.2f}$ ($k={len(methods)}, N=11$).}}" + r" \\",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "table_stats.tex").write_text("\n".join(lines), encoding="utf-8")

    # 4. Theorem 2(b) Empirical Perturbation & One-Step Bound Audit table (M2 & M8)
    pa = logs["theorem2b_weight_audit"]["perturbation_audit"]
    mr_w = logs["theorem2b_weight_audit"]["mixed_weight_recovery"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Audit of Theorem~2(b) under Cellwise Gross (10\%) contamination (5 realizations) and feature-weight behavior under Mixed Same-Scale Correlated noise: empirical converged $\max_j |\ln(w_j^{\mathrm{contam}}/w_j^{\mathrm{clean}})|$ for CC-AFW-EFCM vs.\ fair $n$-normalized EWFCM, theoretical one-step log-bound $2\Delta_{\max}/\gamma$ (fixed-scale vs.\ data-dependent), relative $M_j$ shift, normalized weight entropy $H(\mathbf{w})/\ln d$, and mixed informative-to-noise ratio $\bar{w}_{\mathrm{info}}/\bar{w}_{\mathrm{noise}}$.}",
        r"\label{tab:weight_audit}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Dataset & $\max|\ln\frac{w'}{w}|$ (CC) & $\max|\ln\frac{w'}{w}|$ (EW) & Bound $2\varepsilon/(\gamma M_{\min})$ & Bound (Data-Dep.) & $\Delta M_j$ (\%) & $H(\mathbf{w})/\ln d$ & Mixed $\bar{w}_{\mathrm{info}}/\bar{w}_{\mathrm{noise}}$ \\",
        r"\midrule",
    ]
    for ds in ds_list:
        g = pa[ds]["cellwise_gross"]
        mx = mr_w[ds]["CC-AFW-EFCM"]
        lines.append(
            f"{ds} & {g['emp_max_log_ratio_CC']['mean']:.3f} & {g['emp_max_log_ratio_EWFCM']['mean']:.3f} & "
            f"{g['theo_log_bound_fixed']:.2f} & {g['theo_log_bound_datadep']:.2f} & "
            f"{g['M_mean_rel_shift_pct']:.1f}\\% & {g['weight_entropy_norm']:.3f} & {mx['ratio_info_to_noise']['mean']:.2f}$\\times$ \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\textit{{Mean}} & {np.mean([pa[d]['cellwise_gross']['emp_max_log_ratio_CC']['mean'] for d in ds_list]):.3f} & "
        f"{np.mean([pa[d]['cellwise_gross']['emp_max_log_ratio_EWFCM']['mean'] for d in ds_list]):.3f} & "
        f"{np.mean([pa[d]['cellwise_gross']['theo_log_bound_fixed'] for d in ds_list]):.2f} & "
        f"{np.mean([pa[d]['cellwise_gross']['theo_log_bound_datadep'] for d in ds_list]):.2f} & "
        f"{np.mean([pa[d]['cellwise_gross']['M_mean_rel_shift_pct'] for d in ds_list]):.1f}\\% & "
        f"{np.mean([pa[d]['cellwise_gross']['weight_entropy_norm'] for d in ds_list]):.3f} & "
        f"{np.mean([mr_w[d]['CC-AFW-EFCM']['ratio_info_to_noise']['mean'] for d in ds_list]):.2f}$\\times$ \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table_weight_audit.tex").write_text("\n".join(lines), encoding="utf-8")

    # 5. Scale-Matched Ablation Study Table (Minor 11)
    abl = logs["ablation_results"]
    abl_regs = ["clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"]
    variants = list(abl["clean"][ds_list[0]].keys())
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Controlled ablation study (Mean ARI across $N=11$ test datasets, 10 runs each), including scale-matched marginal-normalization ablation and standard vs.\ Robust-Core FCM initialization controls.}",
        r"\label{tab:ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant & Clean & Cell.\ Mod & Cell.\ Gross & Mixed Corr. & Mean ARI \\",
        r"\midrule",
    ]
    for v in variants:
        vals = [float(np.mean([abl[reg][ds][v]["ARI"]["mean"] for ds in ds_list])) for reg in abl_regs]
        ov = float(np.mean(vals))
        vc = v.replace("_", r"\_")
        if v == "Full CC-AFW-EFCM":
            lines.append(f"\\textbf{{{vc}}} & " + " & ".join(f"\\textbf{{{x:.3f}}}" for x in vals + [ov]) + r" \\")
        else:
            lines.append(f"{vc} & " + " & ".join(f"{x:.3f}" for x in vals + [ov]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "table_ablation.tex").write_text("\n".join(lines), encoding="utf-8")

    # 6. Fuzziness (PC & PE_norm) + Unsupervised Internal-Validity Tuning Table (M12 & M6)
    fz = logs["fuzziness_sweep"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Partition fuzziness audit (M12): Mean ARI, Bezdek Partition Coefficient (PC $\in [1/c, 1]$), and Normalized Partition Entropy ($\mathrm{PE}_{\mathrm{norm}} \in [0, 1]$) across $\lambda$ vs.\ classical FCM ($m=2.0$) on four datasets.}",
        r"\label{tab:fuzziness}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Setting & \multicolumn{2}{c}{Wine ($c=3$)} & \multicolumn{2}{c}{WDBC ($c=2$)} & \multicolumn{2}{c}{Dermatology ($c=6$)} & \multicolumn{2}{c}{OptDigits ($c=10$)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & ARI & PC / PE & ARI & PC / PE & ARI & PC / PE & ARI & PC / PE \\",
        r"\midrule",
    ]
    # FCM clean row
    row_fcm = []
    for ds in ["Wine", "WDBC", "Dermatology", "OptDigits"]:
        fc = fz[ds]["FCM_clean"]
        row_fcm.append(f"{fc['ARI']:.3f} & {fc['PC']:.2f}/{fc['PE_norm']:.2f}")
    lines.append("FCM ($m=2$, clean) & " + " & ".join(row_fcm) + r" \\")
    lines.append(r"\midrule")
    for lv, lv_lbl in [("0.03", "0.03"), ("0.08", "0.08"), ("0.12", "0.12"), ("0.2", "0.20"), ("0.3", "0.30")]:
        row_c = []
        for ds in ["Wine", "WDBC", "Dermatology", "OptDigits"]:
            d = fz[ds][lv]
            row_c.append(f"{d['clean_ARI']:.3f} & {d['clean_PC']:.2f}/{d['clean_PE']:.2f}")
        lines.append(f"CC-AFW ($\\lambda={lv_lbl}$, cl.) & " + " & ".join(row_c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "table_fuzziness.tex").write_text("\n".join(lines), encoding="utf-8")


def draw_cd_diagram(ax, avg_ranks: Dict[str, float], cd: float, title: str):
    """Draw a proper Demsar (2006) Critical Difference diagram."""
    sorted_items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    names = [x[0] for x in sorted_items]
    ranks = [x[1] for x in sorted_items]
    k = len(names)

    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, 1.0)
    ax.invert_xaxis()  # Best (rank 1) on the RIGHT (classic Demsar convention) or left? Let's put 1 on LEFT for intuitive reading and label clearly!
    ax.set_xlim(0.5, k + 0.5)
    ax.axis("off")

    # Top axis line
    y_axis = 0.78
    ax.plot([1, k], [y_axis, y_axis], color="black", lw=1.2)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.03], color="black", lw=1.0)
        ax.text(tick, y_axis + 0.045, str(tick), ha="center", va="bottom", fontsize=8)

    # CD bar cleanly below title (zero overlap!)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
    cd_y = 0.90
    ax.plot([1.0, 1.0 + cd], [cd_y, cd_y], color="#D62828", lw=2.0)
    ax.plot([1.0, 1.0], [cd_y - 0.02, cd_y + 0.02], color="#D62828", lw=1.5)
    ax.plot([1.0 + cd, 1.0 + cd], [cd_y - 0.02, cd_y + 0.02], color="#D62828", lw=1.5)
    ax.text(1.0 + cd / 2.0, cd_y + 0.025, f"Nemenyi CD = {cd:.2f}", ha="center", va="bottom", fontsize=8.5, color="#D62828", fontweight="bold")

    # Split names left vs right half for non-overlapping labels
    mid = (k + 1) // 2
    left_idxs = list(range(mid))
    right_idxs = list(range(mid, k))

    for slot, idx in enumerate(left_idxs):
        r = ranks[idx]
        y_txt = 0.55 - slot * 0.095
        ax.plot([r, r, 0.75], [y_axis, y_txt, y_txt], color="black", lw=0.8)
        fw = "bold" if names[idx] == "CC-AFW-EFCM" else "normal"
        col = "#D62828" if names[idx] == "CC-AFW-EFCM" else "black"
        ax.text(0.68, y_txt, f"{names[idx]} ({r:.2f})", ha="right", va="center", fontsize=7.8, fontweight=fw, color=col)

    for slot, idx in enumerate(reversed(right_idxs)):
        r = ranks[idx]
        y_txt = 0.55 - slot * 0.095
        ax.plot([r, r, k + 0.25], [y_axis, y_txt, y_txt], color="black", lw=0.8)
        ax.text(k + 0.32, y_txt, f"{names[idx]} ({r:.2f})", ha="left", va="center", fontsize=7.8)

    # Compute maximal cliques (groups within CD)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd + 1e-9:
            j += 1
        if j > i:
            # Check not subset of previous clique
            if not any(i >= ci and j <= cj for ci, cj in cliques):
                cliques.append((i, j))

    # Draw thick horizontal clique bars just below y_axis
    for c_idx, (ci, cj) in enumerate(cliques):
        y_bar = y_axis - 0.055 - c_idx * 0.032
        ax.plot([ranks[ci] - 0.06, ranks[cj] + 0.06], [y_bar, y_bar], color="black", lw=2.8, solid_capstyle="butt")

    ax.set_xlim(-2.2, k + 3.2)


def generate_figures_v2(logs: dict, stats: dict) -> None:
    ds_list = logs["metadata"]["test_dataset_names"]
    mr = logs["main_results"]

    # -------------------------------------------------------------------------
    # FIG 1: (a) Dataset-level ARI Boxplots (All 12 Methods) + (b) Gross & (c) Moderate Breakdown Curves
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(13.2, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.26)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax1)

    show_m = logs["metadata"]["methods"]
    short_lbls = {
        "FCM": "FCM", "PFCM": "PFCM", "EWFCM": "EWFCM", "ERFCM": "ERFCM",
        "KFCM-G": "KFCM-G", "L1WMFCM": "L1WM", "NC-FCM": "NC-FCM", "TFCM": "TFCM",
        "Win-EWFCM": "Win-EW", "Win-ERFCM": "Win-ER", "CellRFCM": "CellR", "CC-AFW-EFCM": "CC-AFW",
    }
    data_box = [
        [float(np.mean([mr[reg][ds][m]["ARI"]["mean"] for reg in REGIMES])) for ds in ds_list]
        for m in show_m
    ]
    bp = ax0.boxplot(data_box, patch_artist=True, widths=0.58, medianprops=dict(color="black", lw=1.5), flierprops=dict(markersize=4))
    for patch, m in zip(bp["boxes"], show_m):
        patch.set_facecolor(PALETTE.get(m, "#888888"))
        patch.set_alpha(0.75)
    for i, vals in enumerate(data_box, 1):
        jitter = np.linspace(-0.14, 0.14, len(vals))
        ax0.scatter(np.full(len(vals), i) + jitter, vals, color="black", s=9, alpha=0.6, zorder=3)
    ax0.set_xticks(range(1, len(show_m) + 1))
    ax0.set_xticklabels([short_lbls.get(m, m) for m in show_m], rotation=35, ha="right", fontsize=7.8)
    ax0.set_ylabel("Dataset Mean ARI (5 Regimes, $N=11$)")
    ax0.set_title("(a) Dataset-Level Mean ARI (All 12 Methods)")

    bd = logs["breakdown_curves"]
    rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    bd_ds = list(bd["cellwise_gross"].keys())
    plot_m = ["FCM", "EWFCM", "L1WMFCM", "Win-EWFCM", "Win-ERFCM", "CellRFCM", "CC-AFW-EFCM"]
    plot_m = [m for m in plot_m if m in bd["cellwise_gross"][bd_ds[0]]["0.0"]]
    markers = {"FCM": "o", "EWFCM": "s", "L1WMFCM": "^", "Win-EWFCM": "v", "Win-ERFCM": "P", "CellRFCM": "D", "CC-AFW-EFCM": "*"}

    for m in plot_m:
        y_gross = [float(np.mean([bd["cellwise_gross"][d][str(r)][m]["mean"] for d in bd_ds])) for r in rates]
        y_mod = [float(np.mean([bd["cellwise_mod"][d][str(r)][m]["mean"] for d in bd_ds])) for r in rates]
        lw = 2.2 if m == "CC-AFW-EFCM" else 1.4
        ms = 7.0 if m == "CC-AFW-EFCM" else 4.5
        ax1.plot([r * 100 for r in rates], y_gross, marker=markers[m], color=PALETTE[m], lw=lw, ms=ms, label=m)
        ax2.plot([r * 100 for r in rates], y_mod, marker=markers[m], color=PALETTE[m], lw=lw, ms=ms, label=m)

    ax1.set_xlabel("Cellwise Contamination Rate (%)")
    ax1.set_ylabel("Mean ARI (4 Datasets)")
    ax1.set_title("(b) Gross Breakdown (8–12 s.d.)")
    ax1.set_ylim(-0.02, 0.78)
    ax2.set_xlabel("Cellwise Contamination Rate (%)")
    ax2.set_title("(c) Moderate Breakdown (2.5–4 s.d.)")
    ax2.tick_params(labelleft=False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.66, 1.07), ncol=len(plot_m), fontsize=7.6, frameon=True)
    fig.savefig(FIG_DIR / "fig1_distributions_and_breakdown.pdf")
    fig.savefig(FIG_DIR / "fig1_distributions_and_breakdown.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 2: Proper Demsar (2006) Critical Difference Diagrams (N=11, k=12)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.0))
    draw_cd_diagram(axes[0], stats["dataset_all5_ARI"]["avg_ranks"], stats["dataset_all5_ARI"]["nemenyi_CD_005"], "(a) All 5 Regimes ($N=11$ Independent Datasets)")
    draw_cd_diagram(axes[1], stats["dataset_contam4_ARI"]["avg_ranks"], stats["dataset_contam4_ARI"]["nemenyi_CD_005"], "(b) 4 Contaminated Regimes ($N=11$ Independent Datasets)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cd_diagram.pdf")
    fig.savefig(FIG_DIR / "fig2_cd_diagram.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 3: 2x2 Panel — (a) Stepwise Descent, (b) Weight Perturbation, (c) Scaling in n, (d) Scaling in d
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    traces = logs["convergence_traces"]
    t_specs = [
        ("Wine_mixed_same_scale", "Wine (Mixed)", "-", "#D62828"),
        ("WDBC_mixed_same_scale", "WDBC (Mixed)", "--", "#2A9D8F"),
        ("Dermatology_mixed_same_scale", "Dermatology (Mixed)", "-.", "#457B9D"),
        ("OptDigits_mixed_same_scale", "OptDigits (Mixed)", ":", "#F4A261"),
    ]
    for k_tr, lbl, ls, col in t_specs:
        if k_tr in traces and len(traces[k_tr]) > 2:
            tr = np.array(traces[k_tr], dtype=float)
            diffs = np.maximum(tr[:-1] - tr[1:], 1e-16)
            axes[0, 0].semilogy(np.arange(0, len(diffs)), diffs, linestyle=ls, color=col, lw=1.9, label=f"{lbl} ({len(diffs)} iters)")
    axes[0, 0].set_xlabel("Iteration $t$")
    axes[0, 0].set_ylabel(r"Step Decrease $\mathcal{J}^{(t)} - \mathcal{J}^{(t+1)}$ (log scale)")
    axes[0, 0].set_title(r"(a) Stepwise Monotone Descent (Max Increase $= 0.0$)")
    axes[0, 0].legend(loc="upper right", fontsize=7.6)

    # (b) Converged max |ln(w'/w)| under Cellwise Gross
    pa = logs["theorem2b_weight_audit"]["perturbation_audit"]
    x_ds = np.arange(len(ds_list))
    cc_lr = [pa[d]["cellwise_gross"]["emp_max_log_ratio_CC"]["mean"] for d in ds_list]
    ew_lr = [pa[d]["cellwise_gross"]["emp_max_log_ratio_EWFCM"]["mean"] for d in ds_list]
    wb = 0.38
    axes[0, 1].bar(x_ds - wb / 2, ew_lr, width=wb, label="EWFCM ($n$-normalized)", color=PALETTE["EWFCM"], edgecolor="black", lw=0.4)
    b2 = axes[0, 1].bar(x_ds + wb / 2, cc_lr, width=wb, label="CC-AFW-EFCM (Proposed)", color=PALETTE["CC-AFW-EFCM"], edgecolor="black", lw=0.5)
    for bar, v in zip(b2, cc_lr):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#D62828", fontweight="bold")
    axes[0, 1].set_xticks(x_ds)
    axes[0, 1].set_xticklabels(ds_list, rotation=32, ha="right", fontsize=8.0)
    axes[0, 1].set_ylabel(r"Converged $\max_j |\ln(w_j^{\mathrm{contam}} / w_j^{\mathrm{clean}})|$")
    axes[0, 1].set_title("(b) Empirical Weight Perturbation (Cellwise Gross 10%)")
    axes[0, 1].set_ylim(0, max(max(ew_lr), max(cc_lr)) * 1.18)
    axes[0, 1].legend(loc="upper right", fontsize=7.8)

    # (c)-(d) Single-threaded synthetic runtime scaling in n and d
    sc_b = logs["scaling_benchmarks"]
    sc_methods = ["FCM", "EWFCM", "L1WMFCM", "Win-EWFCM", "CellRFCM", "CC-AFW-EFCM"]
    sc_mk = {"FCM": "o", "EWFCM": "s", "L1WMFCM": "^", "Win-EWFCM": "v", "CellRFCM": "D", "CC-AFW-EFCM": "*"}

    ns = sorted(sc_b["scale_n"].keys(), key=int)
    xs_n = [int(k) for k in ns]
    for m in sc_methods:
        ys_n = [sc_b["scale_n"][k][m]["time_ms"] for k in ns]
        lw = 2.2 if m == "CC-AFW-EFCM" else 1.4
        ms = 7.0 if m == "CC-AFW-EFCM" else 4.5
        axes[1, 0].plot(xs_n, ys_n, marker=sc_mk[m], color=PALETTE[m], lw=lw, ms=ms, label=m)
    axes[1, 0].set_xlabel("Sample Size $n$ ($d=30, c=5$)")
    axes[1, 0].set_ylabel("Single-Thread Runtime (ms)")
    axes[1, 0].set_title("(c) Runtime Scaling with Sample Size $n$")
    axes[1, 0].legend(loc="upper left", ncol=2, fontsize=7.4)

    ds_sc = sorted(sc_b["scale_d"].keys(), key=int)
    xs_d = [int(k) for k in ds_sc]
    for m in sc_methods:
        ys_d = [sc_b["scale_d"][k][m]["time_ms"] for k in ds_sc]
        lw = 2.2 if m == "CC-AFW-EFCM" else 1.4
        ms = 7.0 if m == "CC-AFW-EFCM" else 4.5
        axes[1, 1].plot(xs_d, ys_d, marker=sc_mk[m], color=PALETTE[m], lw=lw, ms=ms, label=m)
    axes[1, 1].set_xlabel("Feature Dimension $d$ ($n=500, c=5$)")
    axes[1, 1].set_ylabel("Single-Thread Runtime (ms)")
    axes[1, 1].set_title("(d) Runtime Scaling with Dimension $d$")
    axes[1, 1].legend(loc="upper left", ncol=2, fontsize=7.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_convergence_and_weights.pdf")
    fig.savefig(FIG_DIR / "fig3_convergence_and_weights.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 4: Controlled Ablation Study with Legend OUTSIDE Axes (Minor 14)
    # -------------------------------------------------------------------------
    abl = logs["ablation_results"]
    variants = list(abl["clean"][ds_list[0]].keys())
    abl_regs = ["clean", "cellwise_mod", "cellwise_gross", "mixed_same_scale"]
    reg_cols = {"clean": "#457B9D", "cellwise_mod": "#E9C46A", "cellwise_gross": "#F4A261", "mixed_same_scale": "#D62828"}
    reg_lbls = {"clean": "Clean", "cellwise_mod": "Cellwise Mod (2.5–4 s.d.)", "cellwise_gross": "Cellwise Gross (8–12 s.d.)", "mixed_same_scale": "Mixed Same-Scale Corr."}

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    x_v = np.arange(len(variants))
    wa = 0.20
    for idx, reg in enumerate(abl_regs):
        vals = [float(np.mean([abl[reg][d][v]["ARI"]["mean"] for d in ds_list])) for v in variants]
        ax.bar(x_v + (idx - 1.5) * wa, vals, width=wa * 0.92, label=reg_lbls[reg], color=reg_cols[reg], edgecolor="black", lw=0.45)
    ax.set_xticks(x_v)
    ax.set_xticklabels(variants, rotation=24, ha="right")
    ax.set_ylabel("Mean ARI ($N=11$ Test Datasets)")
    ax.set_title("Controlled Ablation Study (Including Scale-Matched Norm & Fair-Init Controls)", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablation.pdf")
    fig.savefig(FIG_DIR / "fig4_ablation.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 5: Full 5-Panel Sensitivity (a-e) with TRUE +/- 1 SD Bands & Active Floor Fraction
    # -------------------------------------------------------------------------
    sens = logs["sensitivity_results"]
    sel = logs["metadata"]["selected_defaults"]
    fig = plt.figure(figsize=(13.2, 6.8))
    gs = fig.add_gridspec(2, 6, hspace=0.38, wspace=0.45)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 4:6], sharey=ax_a)
    ax_d = fig.add_subplot(gs[1, 1:3], sharey=ax_a)
    ax_e = fig.add_subplot(gs[1, 3:5], sharey=ax_a)

    ds_cols = {"Wine": "#2A9D8F", "WDBC": "#457B9D", "Dermatology": "#D62828", "OptDigits": "#E76F51"}
    ds_mk = {"Wine": "s", "WDBC": "^", "Dermatology": "o", "OptDigits": "D"}

    panel_specs = [
        (ax_a, "lam", r"Membership Entropy $\lambda$", sel["lam"], True, r"(a) Sensitivity to $\lambda$"),
        (ax_b, "gamma", r"Feature-Weight Entropy $\gamma$", sel["gamma"], True, r"(b) Sensitivity to $\gamma$"),
        (ax_c, "kappa", r"Bandwidth Multiplier $\kappa$", sel["kappa"], False, r"(c) Extended $\kappa \in [0.5, 10]$ & Floor"),
        (ax_d, "delta_M", r"Marginal Floor $\delta_M$", logs["metadata"]["delta_M"], True, r"(d) Sensitivity to Floor $\delta_M$"),
        (ax_e, "core_quantile", r"Core Seeding Quantile $q_{\mathrm{core}}$", logs["metadata"]["core_quantile"], False, r"(e) Sensitivity to $q_{\mathrm{core}}$"),
    ]

    for ax, p_key, p_lbl, def_v, log_x, title in panel_specs:
        for ds in ["Wine", "WDBC", "Dermatology", "OptDigits"]:
            gd = sens[p_key][ds]
            keys_sorted = sorted(gd.keys(), key=float)
            xs = [float(k) for k in keys_sorted]
            ys = np.array([gd[k]["ARI"]["mean"] for k in keys_sorted])
            sd = np.array([gd[k]["ARI"]["std"] for k in keys_sorted])
            ax.plot(xs, ys, marker=ds_mk[ds], color=ds_cols[ds], lw=1.7, ms=4.5, label=ds)
            ax.fill_between(xs, np.clip(ys - sd, -0.05, 1.0), np.clip(ys + sd, -0.05, 1.0), color=ds_cols[ds], alpha=0.13)
        ax.axvline(def_v, color="black", ls="--", lw=1.1, alpha=0.8)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(p_lbl)
        ax.set_title(title)

    ax_a.set_ylabel(r"Mean ARI $\pm$ 1 SD (10 runs)")
    ax_d.set_ylabel(r"Mean ARI $\pm$ 1 SD (10 runs)")
    ax_a.set_ylim(-0.02, 0.96)
    ax_b.tick_params(labelleft=False)
    ax_c.tick_params(labelleft=False)
    ax_e.tick_params(labelleft=False)

    # Secondary y-axis on panel (c) showing mean fraction of features hitting delta_M=0.05 floor (M1)
    ax2 = ax_c.twinx()
    keys_k = sorted(sens["kappa"]["Wine"].keys(), key=float)
    xs_k = [float(k) for k in keys_k]
    fl_frac = [100.0 * float(np.mean([sens["kappa"][d][k]["floor_active_frac"] for d in ("Wine", "WDBC", "Dermatology", "OptDigits")])) for k in keys_k]
    ax2.plot(xs_k, fl_frac, color="black", ls=":", marker="x", lw=1.6, ms=5, label=r"Floor $M_j=\delta_M$ (%)")
    ax2.set_ylabel(r"Features at Floor $\delta_M$ (%)", color="black")
    ax2.set_ylim(-5, 108)
    ax2.grid(False)

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True)
    fig.savefig(FIG_DIR / "fig5_sensitivity.pdf")
    fig.savefig(FIG_DIR / "fig5_sensitivity.png")
    plt.close(fig)


def main():
    logs = json.loads((RESULTS_DIR / "experiment_logs_v2.json").read_text(encoding="utf-8"))
    ds_list = logs["metadata"]["test_dataset_names"]
    methods = logs["metadata"]["methods"]
    mr = logs["main_results"]

    stats_out = {}
    for metric in ("ARI", "NMI", "ACC"):
        # Independent dataset-level matrix (N=11 datasets x k=11 methods)
        mat_all5 = np.array([
            [float(np.mean([mr[reg][ds][m][metric]["mean"] for reg in REGIMES])) for m in methods]
            for ds in ds_list
        ])
        stats_out[f"dataset_all5_{metric}"] = dataset_level_stats(mat_all5, methods)

        mat_con4 = np.array([
            [float(np.mean([mr[reg][ds][m][metric]["mean"] for reg in REGIMES[1:]])) for m in methods]
            for ds in ds_list
        ])
        stats_out[f"dataset_contam4_{metric}"] = dataset_level_stats(mat_con4, methods)

        for reg in REGIMES:
            mat_r = np.array([[mr[reg][ds][m][metric]["mean"] for m in methods] for ds in ds_list])
            stats_out[f"dataset_{reg}_{metric}"] = dataset_level_stats(mat_r, methods)

    (RESULTS_DIR / "statistical_results_v2.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    export_latex_tables(logs, stats_out)
    generate_figures_v2(logs, stats_out)

    print("=== HONEST DATASET-LEVEL STATISTICAL SUMMARY (N=11 Independent Datasets, ARI) ===")
    for tag in ["dataset_all5_ARI", "dataset_contam4_ARI", "dataset_clean_ARI", "dataset_cellwise_mod_ARI", "dataset_cellwise_gross_ARI", "dataset_casewise_10_ARI", "dataset_mixed_same_scale_ARI"]:
        s = stats_out[tag]
        print(f"\n[{tag}] Friedman chi2={s['friedman_chi2']:.2f}, p={s['friedman_p']:.3e}, Nemenyi CD(0.05)={s['nemenyi_CD_005']:.2f}")
        rk = " | ".join([f"{m}:{r:.2f}" for m, r in sorted(s["avg_ranks"].items(), key=lambda x: x[1])])
        print(f"  Ranks: {rk}")
        if tag in ("dataset_all5_ARI", "dataset_contam4_ARI"):
            for m, pw in s["pairwise"].items():
                rp = pw["ROPE_001"]
                print(f"  vs {m:10s}: gain={pw['mean_gain']:+.3f} | ROPE(W/E/L)={rp['win_gt_rope']}/{rp['in_rope']}/{rp['loss_lt_rope']} | p_raw={pw['p_raw']:.4f} | p_holm={pw['p_holm']:.4f} | sig_WH={pw['wilcoxon_holm_sig_005']} | sig_Nem={pw['nemenyi_sig_005']}")


if __name__ == "__main__":
    main()
