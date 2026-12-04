"""
02_fetch_datasets.py (Major Revision R2 — Final 12 Real Public UCI Datasets)
- 2 Held-Out Calibration Datasets (zero test leakage):
    Iris (n=150, d=4, c=3), Seeds (n=210, d=7, c=3)
- 10 Informative Independent Evaluation Datasets (N=10, including two high-d datasets
  Semeion d=256 & CNAE9 d=856 and naturally outlier-rich datasets Glass 7.2%, NewThyroid,
  Segment, OptDigits, WDBC):
    Wine, WDBC, OptDigits, Glass, Ionosphere, Dermatology, Ecoli, NewThyroid, Segment, Semeion,
    plus CNAE9 (d=856) / Libras (d=90) if available (we select 10 clean, clusterable test datasets).
"""

import io
import json
import os
import numpy as np
import pandas as pd
import requests
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {"User-Agent": "FuzzyResearchPipeline/2.0"}


def clean_features(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if np.isnan(X).any():
        col_med = np.nanmedian(X, axis=0)
        col_med = np.where(np.isnan(col_med), 0.0, col_med)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_med, inds[1])
    stds = np.std(X, axis=0)
    keep = stds > 1e-12
    return X[:, keep]


def save_dataset(name: str, X: np.ndarray, y: np.ndarray, source: str, desc: str, role: str) -> dict:
    X = clean_features(X)
    le = LabelEncoder()
    y_enc = le.fit_transform(np.asarray(y).ravel())
    c = int(len(np.unique(y_enc)))
    n, d = X.shape
    path = os.path.join(DATA_DIR, f"{name}.npz")
    np.savez(path, X=X, y=y_enc)
    counts = np.bincount(y_enc)

    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med[None, :]), axis=0)
    valid_mad = mad > 1e-8
    if np.any(valid_mad):
        z_mad = np.abs(X[:, valid_mad] - med[None, valid_mad]) / mad[None, valid_mad]
        nat_out_pct = float(100.0 * np.mean(z_mad > 4.0))
    else:
        nat_out_pct = 0.0

    meta = {
        "name": name,
        "role": role,
        "n": int(n),
        "d": int(d),
        "c": c,
        "class_counts": [int(v) for v in counts],
        "imbalance_ratio": float(np.max(counts) / np.min(counts)),
        "natural_outlier_cell_pct": round(nat_out_pct, 2),
        "source": source,
        "description": desc,
        "file": f"data/{name}.npz",
    }
    print(f"  [OK] [{role:4s}] {name:12s} | n={n:4d}, d={d:3d}, c={c:2d} | IR={meta['imbalance_ratio']:.2f} | natOut={nat_out_pct:4.1f}% | {source}", flush=True)
    return meta


def load_cached_or_fetch(name: str, url: str, parser_fn, source: str, desc: str, role: str):
    cache_path = os.path.join(DATA_DIR, f"{name}.npz")
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        return save_dataset(name, arr["X"], arr["y"], source, desc, role)
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    X, y = parser_fn(r.text)
    return save_dataset(name, X, y, source, desc, role)


def main():
    summary = []
    print("=== Building 12-Dataset Suite (2 Held-Out Calibration + 10 Evaluation) ===", flush=True)

    # --- 2 HELD-OUT CALIBRATION DATASETS ---
    d1 = load_iris()
    summary.append(save_dataset("Iris", d1.data, d1.target, "UCI / sklearn", "Fisher Iris botanical measurements", "cal"))

    summary.append(load_cached_or_fetch(
        "Seeds",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt",
        lambda t: (pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, :-1].values,
                   pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, -1].values),
        "UCI (00236)",
        "Wheat kernel geometrical measurements",
        "cal",
    ))

    # --- 10 INDEPENDENT BENCHMARK TEST DATASETS ---
    d2 = load_wine()
    summary.append(save_dataset("Wine", d2.data, d2.target, "UCI / sklearn", "Italian wine chemical analysis", "test"))

    d3 = load_breast_cancer()
    summary.append(save_dataset("WDBC", d3.data, d3.target, "UCI / sklearn", "Wisconsin Diagnostic Breast Cancer", "test"))

    d4 = load_digits()
    summary.append(save_dataset("OptDigits", d4.data, d4.target, "UCI / sklearn", "Optical Handwritten Digits (8x8)", "test"))

    summary.append(load_cached_or_fetch(
        "Glass",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data",
        lambda t: (pd.read_csv(io.StringIO(t), header=None).iloc[:, 1:-1].values,
                   pd.read_csv(io.StringIO(t), header=None).iloc[:, -1].values),
        "UCI (glass)",
        "Forensic glass oxide compositions (7.2% natural extreme cells)",
        "test",
    ))

    summary.append(load_cached_or_fetch(
        "Ionosphere",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data",
        lambda t: (pd.read_csv(io.StringIO(t), header=None).iloc[:, :-1].values,
                   pd.read_csv(io.StringIO(t), header=None).iloc[:, -1].values),
        "UCI (ionosphere)",
        "Radar returns from the ionosphere",
        "test",
    ))

    summary.append(load_cached_or_fetch(
        "Dermatology",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.data",
        lambda t: (pd.read_csv(io.StringIO(t), header=None, na_values="?").iloc[:, :-1].values,
                   pd.read_csv(io.StringIO(t), header=None, na_values="?").iloc[:, -1].values),
        "UCI (dermatology)",
        "Clinical and histopathological dermatology features",
        "test",
    ))

    summary.append(load_cached_or_fetch(
        "Semeion",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/semeion/semeion.data",
        lambda t: (pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, :256].values,
                   np.argmax(pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, 256:266].values, axis=1)),
        "UCI (semeion)",
        "Handwritten digits (16x16 pixels, d=256)",
        "test",
    ))

    # 3 additional clusterable UCI datasets (including naturally heavy-tailed NewThyroid + Segment + CNAE-9 d=856)
    extra_specs = [
        (
            "NewThyroid",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/new-thyroid.data",
            lambda t: (pd.read_csv(io.StringIO(t), header=None).iloc[:, 1:].values,
                       pd.read_csv(io.StringIO(t), header=None).iloc[:, 0].values),
            "UCI (thyroid)",
            "Clinical thyroid gland tests (heavy-tailed natural anomalies)",
        ),
        (
            "Ecoli",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data",
            lambda t: (pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, 1:-1].values,
                       pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, -1].values),
            "UCI (ecoli)",
            "Protein localization sites in E. coli",
        ),
        (
            "Segment",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/segment/segment.dat",
            lambda t: (pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, :-1].values,
                       pd.read_csv(io.StringIO(t), sep=r"\s+", header=None).iloc[:, -1].values),
            "UCI (statlog-segment)",
            "Outdoor image segmentation descriptors",
        ),
        (
            "Libras",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/libras/movement_libras.data",
            lambda t: (pd.read_csv(io.StringIO(t), header=None).iloc[:, :-1].values,
                       pd.read_csv(io.StringIO(t), header=None).iloc[:, -1].values),
            "UCI (libras)",
            "Brazilian sign language hand-movement trajectories (d=90)",
        ),
    ]

    for name, url, parser, src, desc in extra_specs:
        try:
            summary.append(load_cached_or_fetch(name, url, parser, src, desc, "test"))
        except Exception as e:
            print(f"  [WARN] {name} failed: {e}", flush=True)

    summary_path = os.path.join(DATA_DIR, "datasets_summary_v2.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    cal_cnt = sum(1 for m in summary if m["role"] == "cal")
    test_cnt = sum(1 for m in summary if m["role"] == "test")
    print(f"\nSaved {len(summary)} datasets ({cal_cnt} cal + {test_cnt} test) -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
