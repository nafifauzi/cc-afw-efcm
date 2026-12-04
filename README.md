# CC-AFW-EFCM: Cellwise Correntropy Fuzzy c-Means with Marginal Normalization and Entropy-Regularized Adaptive Feature Weighting

Anonymous supplementary code, cached UCI benchmark datasets, raw experimental logs, statistical tables, and publication figures for double-blind peer review.

## Repository Structure

```text
.
├── 02_fetch_datasets.py         # Fetches and caches the 13 UCI datasets (2 calibration + 11 test)
├── 03_proposed_method.py        # Reference implementation of CC-AFW-EFCM (aligned Half-Quadratic solver)
├── 04_baselines.py              # 11 fair baselines (FCM, PFCM, EWFCM, ERFCM, KFCM-G, L1WMFCM,
│                                #   NC-FCM, TFCM, Win-EWFCM, Win-ERFCM, CellRFCM)
├── 05_run_experiments_v2.py     # Main parallel benchmark, held-out calibration, ablation, sensitivity & scaling
├── 05b_add_win_erfcm.py         # Standalone script to run and merge the Win-ERFCM control baseline
├── 06_statistical_tests_v2.py   # Dataset-level Friedman, Nemenyi CD, Wilcoxon-Holm, ROPE, tables & figures
├── 08_audit_exit_gate4.py       # Automated citation, numeric, LaTeX, and double-blind verification audit
├── 03_methodology.md            # Formal mathematical notation, equations, and theoretical proofs
├── main.tex                     # Double-blind LaTeX manuscript
├── references.bib               # Pure-ASCII verified BibTeX bibliography (44 entries)
├── requirements.txt             # Python dependencies
├── data/                        # Cached .npz UCI datasets (2 calibration + 11 test) + datasets_summary_v2.json
└── results/
    ├── experiment_logs_v2.json  # Complete raw experimental logs (all 12 methods, 5 regimes, ablations, sweeps)
    ├── statistical_results_v2.json
    ├── tables_v2/               # Auto-generated LaTeX tables (Tables 1-7)
    └── figures_v2/              # Publication-ready 300-DPI PDF and PNG figures (Figures 1-5)
```

## Environment Setup

Tested on Python 3.12.7 with NumPy 2.4.6. Install dependencies via:

```bash
pip install -r requirements.txt
```

## Reproducing Results

1. **Regenerate all tables, dataset-level statistical tests ($N=11, k=12$), and figures from the archived raw logs (fast, ~15 seconds):**
   ```bash
   python 06_statistical_tests_v2.py
   ```
2. **Verify 100% numeric, citation, LaTeX, and double-blind consistency of `main.tex`:**
   ```bash
   python 08_audit_exit_gate4.py
   ```
3. **Re-run the full experimental suite from scratch (uses all CPU cores via `joblib.Parallel`; cached datasets in `data/` require no internet access):**
   ```bash
   python 05_run_experiments_v2.py
   ```
   *(To re-download datasets from UCI/scikit-learn, run `python 02_fetch_datasets.py` first.)*

## Summary of Main Results ($N=11$ Independent UCI Test Datasets, 12 Methods)

| Regime | CC-AFW-EFCM | Win-ERFCM | ERFCM | CellRFCM | Win-EWFCM | FCM |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.448 | **0.501** | 0.485 | 0.356 | 0.364 | 0.404 |
| Cellwise Moderate (2.5--4 s.d.) | **0.437** | 0.345 | 0.340 | 0.215 | 0.213 | 0.215 |
| Cellwise Gross (8--12 s.d.) | **0.381** | 0.211 | 0.082 | 0.202 | 0.190 | 0.110 |
| Casewise 10% (Inliers / All pts) | **0.472 / 0.379** | 0.409 / 0.343 | 0.309 / 0.263 | 0.350 / 0.280 | 0.297 / 0.239 | 0.381 / 0.303 |
| Mixed Same-Scale Correlated | **0.374** | 0.225 | 0.174 | 0.195 | 0.204 | 0.138 |
| **Overall Mean ARI (5 Regimes)** | **0.422** | 0.338 | 0.278 | 0.264 | 0.254 | 0.250 |

Dataset-level Friedman test across all 5 regimes ($N=11, k=12$): $\chi^2 = 54.40, p = 9.98 \times 10^{-8}$, Nemenyi $\mathrm{CD}_{0.05} = 5.02$; two-sided pairwise Wilcoxon--Holm tests confirm significant gains over all 11 baselines ($p_{\mathrm{Holm}} \le 0.0176$).
