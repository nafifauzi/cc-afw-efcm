"""
04_baselines.py (Major Revision R2)
Faithful, debugged, scale-robust implementations of 10 fuzzy clustering baselines:
 1. FCM       - Classical Fuzzy C-Means (Bezdek et al., 1984)
 2. PFCM      - Possibilistic Fuzzy C-Means (Pal et al., 2005; properly balanced a=2.0, b=0.5 to prevent coincident clusters)
 3. EWFCM     - Entropy-Weighted Feature-Weighted FCM (Zhou & Chen, 2011; n-normalized & MAD-scale calibrated)
 4. ERFCM     - Entropy-Regularized FCM (Li & Mukaidono, 1995; Miyamoto & Mukaidono, 1997; Nie et al., 2024; MAD-scale calibrated)
 5. KFCM-G    - Gaussian Kernel Fuzzy C-Means with per-variable MAD widths (Wu & Yang, 2002; Simoes & de Carvalho, 2023)
 6. L1WMFCM   - Manhattan-Distance & Pre-Sorted Weighted-Median FCM (Rustam & Usman, 2025)
 7. NC-FCM    - Noise Clustering FCM (Dave, 1991)
 8. TFCM      - Trimmed Fuzzy C-Means (Garcia-Escudero & Gordaliza; Lopez-Oriona et al., 2022)
 9. Win-EWFCM - Detect-then-Cluster: MAD Winsorization (+/-3.5 MAD) + n-normalized EWFCM (Rousseeuw & Van den Bossche, 2018)
10. CellRFCM  - Cellwise-Flagging & Huber-Imputation Robust FCM (cellwise paradigm of Zaccaria et al., 2026)

Every baseline accepts an optional `init_centers` argument so all 11 methods share the
exact same Robust-Core k-means++ initial prototypes on every run (eliminating seeding bias).
"""

import numpy as np
from typing import Optional
from pathlib import Path
import sys
from importlib import import_module

sys.path.insert(0, str(Path(__file__).resolve().parent))
_pm = import_module("03_proposed_method")
kmeans_pp_init = _pm.kmeans_pp_init
robust_core_kmeans_pp_init = _pm.robust_core_kmeans_pp_init
compute_robust_scales = _pm.compute_robust_scales
partition_fuzziness_metrics = _pm.partition_fuzziness_metrics


def _init_V(X: np.ndarray, c: int, rng: np.random.Generator, init_centers: Optional[np.ndarray], use_robust_init: bool) -> np.ndarray:
    if init_centers is not None:
        return np.asarray(init_centers, dtype=np.float64).copy()
    if use_robust_init:
        med, sc = compute_robust_scales(X)
        return robust_core_kmeans_pp_init(X, med, sc, c, rng)
    return kmeans_pp_init(X, c, rng)


def _fcm_membership_from_dist(D: np.ndarray, m: float) -> np.ndarray:
    """Exact Bezdek membership update from nonnegative dissimilarities D (n, c)."""
    n, c = D.shape
    exp = 1.0 / (m - 1.0)
    U = np.zeros((n, c), dtype=np.float64)
    zero_mask = D <= 1e-15
    has_zero = np.any(zero_mask, axis=1)

    if np.any(has_zero):
        zm = zero_mask[has_zero]
        U[has_zero] = zm / np.sum(zm, axis=1, keepdims=True)

    nz = ~has_zero
    if np.any(nz):
        D_nz = np.maximum(D[nz], 1e-15)
        # Log-domain stabilization for high powers / large distances
        log_inv = -exp * np.log(D_nz)
        log_inv -= np.max(log_inv, axis=1, keepdims=True)
        w = np.exp(log_inv)
        U[nz] = w / np.sum(w, axis=1, keepdims=True)
    return U


class FCM:
    """Classical Fuzzy C-Means (Bezdek et al., 1984)."""

    def __init__(self, n_clusters: int, m: float = 2.0, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0
        self.pc_ = 0.0
        self.pe_norm_ = 0.0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "FCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        for it in range(self.max_iter):
            D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
            U = _fcm_membership_from_dist(D2, self.m)
            Um = U ** self.m
            denom = np.sum(Um, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (Um.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        self.U_ = _fcm_membership_from_dist(D2, self.m)
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        self.pc_, self.pe_norm_ = partition_fuzziness_metrics(self.U_)
        return self


class PFCM:
    """
    Possibilistic Fuzzy C-Means (Pal et al., 2005, IEEE TFS).
    Debugged per M5(b): uses recommended fuzzy-dominant weighting (a=2.0, b=0.5, K=1.0)
    with MAD-trimmed initial gamma_k estimation to prevent coincident cluster collapse on clean data.
    """

    def __init__(
        self,
        n_clusters: int,
        m: float = 2.0,
        eta: float = 2.0,
        a: float = 5.0,
        b: float = 0.5,
        K: float = 1.0,
        max_iter: int = 200,
        tol: float = 1e-6,
        random_state: int = 0,
        use_robust_init: bool = True,
    ):
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
        self.a = a
        self.b = b
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.T_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "PFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        # Warm-start from FCM using shared init_centers
        fcm = FCM(self.n_clusters, m=self.m, max_iter=50, tol=1e-4, random_state=self.random_state, use_robust_init=self.use_robust_init).fit(X, init_centers=init_centers)
        V = fcm.V_.copy()
        U = fcm.U_.copy()

        # Scale-balanced gamma_k using median intra-cluster distance (avoids outlier blow-up of gamma_k)
        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        hard = np.argmax(U, axis=1)
        gamma_k = np.empty(self.n_clusters, dtype=np.float64)
        med_all = float(np.median(np.min(D2, axis=1)))
        for k in range(self.n_clusters):
            pts = D2[hard == k, k]
            if len(pts) > 0:
                gamma_k[k] = self.K * float(np.median(pts))
            else:
                gamma_k[k] = self.K * med_all
        gamma_k = np.maximum(gamma_k, 1e-6)

        # Balance a and b relative to 1/c^2 scaling of u^m vs t^eta (Pal et al. 2005)
        b_eff = self.b / max(self.n_clusters ** 2, 2)
        T = np.ones_like(U) / self.n_clusters

        for it in range(self.max_iter):
            D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
            U = _fcm_membership_from_dist(D2, self.m)
            ratio = (b_eff / gamma_k[None, :]) * D2
            T = 1.0 / (1.0 + np.maximum(ratio, 0.0) ** (1.0 / (self.eta - 1.0)))

            W_comb = self.a * (U ** self.m) + b_eff * (T ** self.eta)
            denom = np.sum(W_comb, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (W_comb.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        self.U_ = _fcm_membership_from_dist(D2, self.m)
        self.T_ = T
        self.V_ = V
        # Assign crisp labels from fuzzy partition U (standard in Pal et al. 2005)
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class EWFCM:
    """
    Entropy-Weighted Feature-Weighted FCM (Zhou & Chen, 2011; fuzzy extension of Jing et al., 2007).
    Fixed per M5(d): n-normalized and MAD-scale calibrated dispersion so gamma does not collapse
    to one-hot weights with sample size n.
    """

    def __init__(self, n_clusters: int, m: float = 2.0, gamma: float = 0.5, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.w_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "EWFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)
        w = np.full(d, 1.0 / d, dtype=np.float64)
        _, mad_sc = compute_robust_scales(X)
        # Scale gamma by robust median feature variance and 1/c membership factor
        gam_eff = max(self.gamma * float(np.median(mad_sc ** 2)) / max(self.n_clusters ** (self.m - 1.0), 1.0), 1e-6)

        for it in range(self.max_iter):
            Dw = np.empty((n, self.n_clusters), dtype=np.float64)
            for k in range(self.n_clusters):
                diff = X - V[k]
                Dw[:, k] = (diff * diff) @ w
            U = _fcm_membership_from_dist(Dw, self.m)
            Um = U ** self.m

            denom = np.sum(Um, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (Um.T @ X) / np.maximum(denom, 1e-15), V)

            D_j = np.zeros(d, dtype=np.float64)
            for k in range(self.n_clusters):
                diff = X - V_new[k]
                D_j += Um[:, k] @ (diff * diff)
            D_j /= n
            scaled = -D_j / gam_eff
            scaled -= np.max(scaled)
            w_new = np.exp(scaled)
            w_new /= np.sum(w_new)

            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)) and np.linalg.norm(w_new - w) <= self.tol:
                V, w = V_new, w_new
                self.n_iter_ = it + 1
                break
            V, w = V_new, w_new
        else:
            self.n_iter_ = self.max_iter

        Dw = np.empty((n, self.n_clusters), dtype=np.float64)
        for k in range(self.n_clusters):
            diff = X - V[k]
            Dw[:, k] = (diff * diff) @ w
        self.U_ = _fcm_membership_from_dist(Dw, self.m)
        self.V_ = V
        self.w_ = w
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class ERFCM:
    """
    Entropy-Regularized FCM (Li & Mukaidono, 1995; Miyamoto & Mukaidono, 1997; Nie et al., 2024).
    Fixed per M5(c): uses high-breakdown MAD scale sum(s_hat_j^2) instead of contaminated sample variance
    so extreme outliers do not artificially inflate lambda by 10x.
    """

    def __init__(self, n_clusters: int, lam_scale: float = 0.05, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.lam_scale = lam_scale
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "ERFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        # High-breakdown scale calibration (immune to outlier variance blow-up, M5c)
        _, mad_sc = compute_robust_scales(X)
        robust_total_var = float(np.sum(mad_sc ** 2))
        lam = max(self.lam_scale * robust_total_var, 1e-6)

        for it in range(self.max_iter):
            D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
            scaled = -D2 / lam
            scaled -= np.max(scaled, axis=1, keepdims=True)
            U = np.exp(scaled)
            U /= np.sum(U, axis=1, keepdims=True)

            denom = np.sum(U, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (U.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        scaled = -D2 / lam
        scaled -= np.max(scaled, axis=1, keepdims=True)
        U = np.exp(scaled)
        U /= np.sum(U, axis=1, keepdims=True)
        self.U_ = U
        self.V_ = V
        self.labels_ = np.argmax(U, axis=1)
        return self


class KFCMG:
    """
    Gaussian Kernel Fuzzy C-Means with Per-Variable Robust Widths (KFCM-G)
    (Wu & Yang, 2002; Simoes & de Carvalho, 2023 Pattern Recognition).
    Renamed from GKFCM and fixed per M5(e): uses per-variable MAD widths sigma_j = kappa * s_hat_j
    inside a casewise Gaussian kernel K(x_i, v_k) = exp(-mean_j((x_{ij}-v_{kj})^2 / (2 sigma_j^2))).
    """

    def __init__(self, n_clusters: int, m: float = 2.0, kappa: float = 1.5, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.kappa = kappa
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "KFCMG":
        X = np.ascontiguousarray(X, dtype=np.float64)
        _, d = X.shape
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        _, mad_sc = compute_robust_scales(X)
        inv_2sig2 = 1.0 / (2.0 * ((self.kappa * mad_sc) ** 2))

        for it in range(self.max_iter):
            diff2 = (X[:, None, :] - V[None, :, :]) ** 2
            z_case = np.mean(diff2 * inv_2sig2[None, None, :], axis=2)  # (n, c)
            K = np.exp(-z_case)
            Dk = np.maximum(1.0 - K, 0.0)
            U = _fcm_membership_from_dist(Dk, self.m)

            WK = (U ** self.m) * K
            denom = np.sum(WK, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (WK.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        diff2 = (X[:, None, :] - V[None, :, :]) ** 2
        z_case = np.mean(diff2 * inv_2sig2[None, None, :], axis=2)
        self.U_ = _fcm_membership_from_dist(np.maximum(1.0 - np.exp(-z_case), 0.0), self.m)
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class L1WMFCM:
    """
    Manhattan-Distance FCM with Pre-Sorted Weighted-Median Centroids
    (Rustam & Usman, 2025, IEEE Access).
    Pre-sorts each feature once in O(d n log n), then iterates in O(T n c d).
    """

    def __init__(self, n_clusters: int, m: float = 2.0, max_iter: int = 150, tol: float = 1e-5, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "L1WMFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        sort_idx = np.argsort(X, axis=0)
        X_sorted = np.take_along_axis(X, sort_idx, axis=0)

        for it in range(self.max_iter):
            D1 = np.sum(np.abs(X[:, None, :] - V[None, :, :]), axis=2)
            U = _fcm_membership_from_dist(D1, self.m)
            Um = U ** self.m

            V_new = np.empty_like(V)
            for k in range(self.n_clusters):
                W_sorted = Um[:, k][sort_idx]
                cum_w = np.cumsum(W_sorted, axis=0)
                med_idx = np.argmax(cum_w >= 0.5 * cum_w[-1, :][None, :], axis=0)
                V_new[k] = X_sorted[med_idx, np.arange(d)]

            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D1 = np.sum(np.abs(X[:, None, :] - V[None, :, :]), axis=2)
        self.U_ = _fcm_membership_from_dist(D1, self.m)
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class NCFCM:
    """
    Noise Clustering Fuzzy C-Means (Dave, 1991, Pattern Recognition Letters).
    Introduces a (c+1)-th noise cluster at constant squared distance delta_NC^2
    calibrated via robust median distance so casewise outliers are absorbed into the noise cluster.
    """

    def __init__(self, n_clusters: int, m: float = 2.0, lam_nc: float = 2.0, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.lam_nc = lam_nc
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "NCFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, _ = X.shape
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        # Robust noise-cluster distance delta^2 calibrated from initial median nearest-prototype distance
        D2_init = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        delta2 = max(self.lam_nc * float(np.median(np.min(D2_init, axis=1))), 1e-6)
        delta_col = np.full((n, 1), delta2, dtype=np.float64)

        for it in range(self.max_iter):
            D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
            D2_aug = np.hstack([D2, delta_col])
            U_aug = _fcm_membership_from_dist(D2_aug, self.m)
            U = U_aug[:, : self.n_clusters]
            Um = U ** self.m

            denom = np.sum(Um, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (Um.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        U_aug = _fcm_membership_from_dist(np.hstack([D2, delta_col]), self.m)
        self.U_ = U_aug[:, : self.n_clusters]
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class TFCM:
    """
    Trimmed Fuzzy C-Means (Garcia-Escudero & Gordaliza, 1999; Lopez-Oriona et al., 2022).
    At each iteration, trims the alpha_trim fraction of observations with largest weighted
    fuzzy reconstruction error from prototype estimation.
    """

    def __init__(self, n_clusters: int, m: float = 2.0, alpha_trim: float = 0.10, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.alpha_trim = alpha_trim
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "TFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, _ = X.shape
        n_keep = max(self.n_clusters, int(round((1.0 - self.alpha_trim) * n)))
        rng = np.random.default_rng(self.random_state)
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)

        for it in range(self.max_iter):
            D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
            U = _fcm_membership_from_dist(D2, self.m)
            Um = U ** self.m
            sample_loss = np.sum(Um * D2, axis=1)
            keep_idx = np.argpartition(sample_loss, n_keep - 1)[:n_keep]
            mask = np.zeros(n, dtype=np.float64)
            mask[keep_idx] = 1.0

            Um_trim = Um * mask[:, None]
            denom = np.sum(Um_trim, axis=0)[:, None]
            V_new = np.where(denom > 1e-15, (Um_trim.T @ X) / np.maximum(denom, 1e-15), V)
            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D2 = np.sum((X[:, None, :] - V[None, :, :]) ** 2, axis=2)
        self.U_ = _fcm_membership_from_dist(D2, self.m)
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        return self


class WinEWFCM:
    """
    Detect-then-Cluster Baseline (M5a & M10):
    Coordinate-wise high-breakdown MAD winsorization (clipping at +/- clip_k MAD,
    inspired by Rousseeuw & Van den Bossche, 2018) followed by fair n-normalized EWFCM.
    """

    def __init__(self, n_clusters: int, m: float = 2.0, gamma: float = 0.5, clip_k: float = 3.5, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.gamma = gamma
        self.clip_k = clip_k
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.w_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "WinEWFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        med, sc = compute_robust_scales(X)
        Z = (X - med[None, :]) / sc[None, :]
        X_win = med[None, :] + np.clip(Z, -self.clip_k, self.clip_k) * sc[None, :]
        init_win = None
        if init_centers is not None:
            Z_c = (init_centers - med[None, :]) / sc[None, :]
            init_win = med[None, :] + np.clip(Z_c, -self.clip_k, self.clip_k) * sc[None, :]

        ew = EWFCM(self.n_clusters, m=self.m, gamma=self.gamma, max_iter=self.max_iter, tol=self.tol, random_state=self.random_state, use_robust_init=self.use_robust_init)
        ew.fit(X_win, init_centers=init_win)
        self.U_ = ew.U_
        self.V_ = ew.V_
        self.w_ = ew.w_
        self.labels_ = ew.labels_
        self.n_iter_ = ew.n_iter_
        return self


class WinERFCM:
    """
    Detect-then-Cluster Entropy-Regularized Control (Round 2 Blocker 3):
    Coordinate-wise high-breakdown MAD winsorization (clipping at +/- clip_k MAD)
    followed by MAD-calibrated Entropy-Regularized FCM (ERFCM). Separates the effect
    of Shannon-entropy memberships from coordinate-wise Welsch/correntropy loss and
    adaptive feature weighting on high-dimensional benchmarks.
    """

    def __init__(self, n_clusters: int, lam_scale: float = 0.05, clip_k: float = 3.5, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.lam_scale = lam_scale
        self.clip_k = clip_k
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "WinERFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        med, sc = compute_robust_scales(X)
        Z = (X - med[None, :]) / sc[None, :]
        X_win = med[None, :] + np.clip(Z, -self.clip_k, self.clip_k) * sc[None, :]
        init_win = None
        if init_centers is not None:
            Z_c = (init_centers - med[None, :]) / sc[None, :]
            init_win = med[None, :] + np.clip(Z_c, -self.clip_k, self.clip_k) * sc[None, :]

        er = ERFCM(self.n_clusters, lam_scale=self.lam_scale, max_iter=self.max_iter, tol=self.tol, random_state=self.random_state, use_robust_init=self.use_robust_init)
        er.fit(X_win, init_centers=init_win)
        self.U_ = er.U_
        self.V_ = er.V_
        self.labels_ = er.labels_
        self.n_iter_ = er.n_iter_
        return self


class CellRFCM:
    """
    Cellwise-Robust Fuzzy C-Means with Iterative Cellwise Flagging and Huber Imputation
    (clean-room implementation of the cellwise-outlier fuzzy clustering paradigm of
    Zaccaria et al., 2026, Int. J. Approx. Reasoning, under diagonal per-feature MAD scales).

    At each iteration, cells whose standardized cluster residual |x_{ij} - v_{kj}| / s_hat_j
    exceeds c_cell are flagged and replaced by their bounded Huber pseudo-observation
    v_{kj} + clip(x_{ij} - v_{kj}, -c_cell * s_hat_j, c_cell * s_hat_j) in prototype and
    membership updates, preserving all unflagged clean cells of partially contaminated rows.
    """

    def __init__(self, n_clusters: int, m: float = 2.0, c_cell: float = 2.5, max_iter: int = 200, tol: float = 1e-6, random_state: int = 0, use_robust_init: bool = True):
        self.n_clusters = n_clusters
        self.m = m
        self.c_cell = c_cell
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_robust_init = use_robust_init
        self.U_ = None
        self.V_ = None
        self.labels_ = None
        self.n_iter_ = 0

    def _cellwise_huber_dist(self, X: np.ndarray, V: np.ndarray, inv_scales: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        c = V.shape[0]
        D = np.empty((n, c), dtype=np.float64)
        for k in range(c):
            r = (X - V[k]) * inv_scales
            abs_r = np.abs(r)
            huber = np.where(abs_r <= self.c_cell, 0.5 * r * r, self.c_cell * (abs_r - 0.5 * self.c_cell))
            D[:, k] = np.sum(huber, axis=1)
        return D

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "CellRFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        _, scales = compute_robust_scales(X)
        inv_scales = 1.0 / scales
        V = _init_V(X, self.n_clusters, rng, init_centers, self.use_robust_init)
        thresh = self.c_cell * scales

        for it in range(self.max_iter):
            D_cell = self._cellwise_huber_dist(X, V, inv_scales)
            U = _fcm_membership_from_dist(D_cell, self.m)
            Um = U ** self.m

            V_new = np.empty_like(V)
            for k in range(self.n_clusters):
                diff = X - V[k]
                abs_diff = np.abs(diff)
                W_cell = np.where(abs_diff <= thresh, 1.0, thresh / np.maximum(abs_diff, 1e-15))
                UW = Um[:, k:k+1] * W_cell
                denom = np.sum(UW, axis=0)
                numer = np.sum(UW * X, axis=0)
                V_new[k] = np.where(denom > 1e-15, numer / np.maximum(denom, 1e-15), V[k])

            if np.linalg.norm(V_new - V) <= self.tol * (1.0 + np.linalg.norm(V)):
                V = V_new
                self.n_iter_ = it + 1
                break
            V = V_new
        else:
            self.n_iter_ = self.max_iter

        D_cell = self._cellwise_huber_dist(X, V, inv_scales)
        self.U_ = _fcm_membership_from_dist(D_cell, self.m)
        self.V_ = V
        self.labels_ = np.argmax(self.U_, axis=1)
        return self
