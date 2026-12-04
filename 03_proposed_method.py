"""
03_proposed_method.py (Major Revision R1)
Exact implementation of CC-AFW-EFCM aligned 100% with 03_methodology.md (Revision R1):
- Clean notation: M_j (marginal correntropy dispersion), delta_M (floor), tau (tol)
- Exact superscript order matching Algorithm 1: S^(t+1) -> V^(t+1) -> L_bar^(t+1) -> w^(t+1) -> U^(t+1)
- Tracks exact max_obj_increase (for M4 numerical monotonicity audit), floor_active_fraction (for M1),
  Partition Coefficient (PC), Normalized Partition Entropy (PE_norm) (for M12), and normalized weight entropy.
"""

import numpy as np
from typing import Optional, Tuple


def compute_robust_scales(
    X: np.ndarray,
    eps_scale: float = 1e-8,
    eps_std: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature medians and 50%-breakdown MAD scales with IQR -> std fallback."""
    medians = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - medians[None, :]), axis=0)
    q75, q25 = np.percentile(X, [75, 25], axis=0)
    iqr = (q75 - q25) / 1.34898
    std = np.std(X, axis=0)

    scales = np.where(
        mad >= eps_scale,
        mad,
        np.where(iqr >= eps_scale, iqr, np.maximum(std, eps_std)),
    )
    return medians, scales


def kmeans_pp_init(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Standard deterministic-seed k-means++ seeding."""
    n, d = X.shape
    centers = np.empty((n_clusters, d), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = X[first_idx]
    min_sq_dists = np.sum((X - centers[0]) ** 2, axis=1)

    for k in range(1, n_clusters):
        total = float(np.sum(min_sq_dists))
        if total <= 1e-15 or not np.isfinite(total):
            idx = int(rng.integers(0, n))
        else:
            probs = min_sq_dists / total
            idx = int(rng.choice(n, p=probs))
        centers[k] = X[idx]
        new_sq = np.sum((X - centers[k]) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, new_sq)
    return centers


def robust_core_kmeans_pp_init(
    X: np.ndarray,
    medians: np.ndarray,
    scales: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    core_quantile: float = 0.85,
    clip_val: float = 4.0,
) -> np.ndarray:
    """
    Unsupervised Robust-Core k-means++ seeding (applied identically to all methods in R2).
    """
    n, _ = X.shape
    Z = (X - medians[None, :]) / scales[None, :]
    q_scores = np.median(np.abs(Z), axis=1)
    Z_clipped = np.clip(Z, -clip_val, clip_val)

    if core_quantile >= 1.0:
        core_idx = np.arange(n)
    else:
        thresh = np.quantile(q_scores, core_quantile)
        core_idx = np.where(q_scores <= thresh)[0]
        if len(core_idx) < n_clusters:
            core_idx = np.arange(n)

    Z_core = Z_clipped[core_idx]
    X_core = X[core_idx]
    n_core = len(core_idx)

    chosen_local = []
    first = int(rng.integers(0, n_core))
    chosen_local.append(first)
    min_sq = np.sum((Z_core - Z_core[first]) ** 2, axis=1)

    for _ in range(1, n_clusters):
        total = float(np.sum(min_sq))
        if total <= 1e-15 or not np.isfinite(total):
            nxt = int(rng.integers(0, n_core))
        else:
            probs = min_sq / total
            nxt = int(rng.choice(n_core, p=probs))
        chosen_local.append(nxt)
        new_sq = np.sum((Z_core - Z_core[nxt]) ** 2, axis=1)
        min_sq = np.minimum(min_sq, new_sq)

    return X_core[chosen_local].copy()


def partition_fuzziness_metrics(U: np.ndarray) -> Tuple[float, float]:
    """Compute Bezdek Partition Coefficient (PC) and Normalized Partition Entropy (PE_norm)."""
    n, c = U.shape
    pc = float(np.sum(U * U) / n)
    u_safe = np.clip(U, 1e-300, 1.0)
    pe_norm = float(-np.sum(U * np.log(u_safe)) / (n * np.log(max(c, 2))))
    return pc, pe_norm


def _log_softmax_neg(vals: np.ndarray, temp: float, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax(-vals / temp)."""
    scaled = -vals / max(temp, 1e-12)
    m = np.max(scaled, axis=axis, keepdims=True)
    ex = np.exp(scaled - m)
    probs = ex / np.sum(ex, axis=axis, keepdims=True)
    return np.clip(probs, 1e-300, 1.0)


class CCAFWEFCM:
    """
    Cellwise Correntropy-Driven Adaptive Feature-Weighted Entropy-Regularized Fuzzy C-Means
    (Revision R1 — exact aligned HQ solver + full diagnostic telemetry).
    """

    def __init__(
        self,
        n_clusters: int,
        lam: float = 0.05,
        gamma: float = 0.25,
        kappa: float = 1.50,
        delta_M: float = 0.05,
        core_quantile: float = 0.85,
        max_iter: int = 200,
        tol: float = 1e-6,
        random_state: int = 0,
        use_cellwise: bool = True,
        use_feature_weights: bool = True,
        use_robust_loss: bool = True,
        use_marginal_norm: bool = True,
        use_robust_init: bool = True,
        cluster_specific_weights: bool = False,
        scale_match_ablation: bool = False,
    ):
        self.n_clusters = n_clusters
        self.lam = lam
        self.gamma = gamma
        self.kappa = kappa
        self.delta_M = delta_M
        self.core_quantile = core_quantile
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.use_cellwise = use_cellwise
        self.use_feature_weights = use_feature_weights
        self.use_robust_loss = use_robust_loss
        self.use_marginal_norm = use_marginal_norm
        self.use_robust_init = use_robust_init
        self.cluster_specific_weights = cluster_specific_weights
        self.scale_match_ablation = scale_match_ablation

        # Fitted attributes & diagnostics
        self.U_: Optional[np.ndarray] = None
        self.V_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.sigma_: Optional[np.ndarray] = None
        self.M_raw_: Optional[np.ndarray] = None
        self.M_: Optional[np.ndarray] = None
        self.floor_active_frac_: float = 0.0
        self.obj_history_: list = []
        self.n_iter_: int = 0
        self.max_obj_increase_: float = 0.0
        self.monotone_violations_: int = 0
        self.pc_: float = 0.0
        self.pe_norm_: float = 0.0
        self.weight_entropy_norm_: float = 0.0

    def _compute_loss_and_rel(
        self,
        X: np.ndarray,
        V: np.ndarray,
        inv_2sig2: np.ndarray,
        inv_M: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        diff = X[:, None, :] - V[None, :, :]
        z = (diff * diff) * inv_2sig2[None, None, :]

        if not self.use_robust_loss:
            L_bar = z * inv_M[None, None, :]
            S = np.ones_like(z)
            return L_bar, S

        if self.use_cellwise:
            S = np.exp(-z)
            L_bar = (1.0 - S) * inv_M[None, None, :]
            return L_bar, S
        else:
            z_case = np.mean(z, axis=2, keepdims=True)
            s_case = np.exp(-z_case)
            mean_inv_M = float(np.mean(inv_M))
            S = np.broadcast_to(s_case, z.shape).copy()
            L_bar = np.broadcast_to((1.0 - s_case) * mean_inv_M, z.shape).copy()
            return L_bar, S

    def _weighted_dist(self, L_bar: np.ndarray, W: np.ndarray) -> np.ndarray:
        if self.cluster_specific_weights:
            return np.sum(L_bar * W[None, :, :], axis=2)
        return L_bar @ W

    def _objective(self, U: np.ndarray, d_ik: np.ndarray, W: np.ndarray, lam_eff: float, gam_eff: float) -> float:
        n = U.shape[0]
        data_term = float(np.sum(U * d_ik)) / n
        u_ent = (lam_eff / n) * float(np.sum(U * np.log(np.clip(U, 1e-300, 1.0))))
        if not self.use_feature_weights:
            w_ent = 0.0
        elif self.cluster_specific_weights:
            w_ent = (gam_eff / self.n_clusters) * float(np.sum(W * np.log(np.clip(W, 1e-300, 1.0))))
        else:
            w_ent = gam_eff * float(np.sum(W * np.log(np.clip(W, 1e-300, 1.0))))
        return data_term + u_ent + w_ent

    def fit(self, X: np.ndarray, init_centers: Optional[np.ndarray] = None) -> "CCAFWEFCM":
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        c = self.n_clusters
        rng = np.random.default_rng(self.random_state)

        # Step 1: High-breakdown per-feature scale & marginal correntropy dispersion M_j
        medians, scales = compute_robust_scales(X)
        self.sigma_ = self.kappa * scales
        inv_2sig2 = 1.0 / (2.0 * (self.sigma_ ** 2))

        z_marg = ((X - medians[None, :]) ** 2) * inv_2sig2[None, :]
        if self.use_robust_loss:
            M_raw = np.mean(1.0 - np.exp(-z_marg), axis=0)
        else:
            M_raw = np.mean(z_marg, axis=0)
        self.M_raw_ = M_raw

        if self.use_marginal_norm:
            self.floor_active_frac_ = float(np.mean(M_raw < self.delta_M))
            self.M_ = np.maximum(M_raw, self.delta_M)
        else:
            self.floor_active_frac_ = 0.0
            self.M_ = np.ones(d, dtype=np.float64)
        inv_M = 1.0 / self.M_

        # Optional scale-matched temperatures for fair ablation (Minor 11)
        lam_eff, gam_eff = self.lam, self.gamma
        if self.scale_match_ablation and (not self.use_marginal_norm):
            med_M = float(np.median(np.maximum(M_raw, self.delta_M)))
            lam_eff = self.lam * med_M
            gam_eff = self.gamma * med_M

        # Step 2: Initialization
        if init_centers is not None:
            V = np.asarray(init_centers, dtype=np.float64).copy()
        elif self.use_robust_init:
            V = robust_core_kmeans_pp_init(X, medians, scales, c, rng, core_quantile=self.core_quantile)
        else:
            V = kmeans_pp_init(X, c, rng)

        if self.cluster_specific_weights:
            W = np.full((c, d), 1.0 / d, dtype=np.float64)
        else:
            W = np.full(d, 1.0 / d, dtype=np.float64)

        # Step 3: Initial loss and membership U^(0) using O(nd) cluster-streaming (zero giant 3D tensor!)
        d_ik = np.empty((n, c), dtype=np.float64)
        for k in range(c):
            diff = X - V[k]
            z = (diff * diff) * inv_2sig2
            if not self.use_robust_loss:
                Lk = z * inv_M
            elif self.use_cellwise:
                Lk = (1.0 - np.exp(-z)) * inv_M
            else:
                z_case = np.mean(z, axis=1, keepdims=True)
                Lk = (1.0 - np.exp(-z_case)) * float(np.mean(inv_M))
            wk = W[k] if self.cluster_specific_weights else W
            d_ik[:, k] = Lk @ wk if Lk.shape[1] == d else Lk[:, 0] * float(np.sum(wk))
        U = _log_softmax_neg(d_ik, lam_eff, axis=1)

        obj_hist = [self._objective(U, d_ik, W, lam_eff, gam_eff)]
        max_inc = 0.0
        violations = 0

        # Step 4: Aligned Half-Quadratic Loop (S^(t+1) -> V^(t+1) -> L^(t+1) -> w^(t+1) -> U^(t+1))
        # Cache-friendly O(nd + nc + cd) streaming over k = 0..c-1 (identical arithmetic, ~4x faster on d>=60)
        mean_inv_M = float(np.mean(inv_M))
        for it in range(self.max_iter):
            V_new = np.empty_like(V)
            for k in range(c):
                # (1) S_k^(t+1) from V_k^(t)
                diff = X - V[k]
                z = (diff * diff) * inv_2sig2
                if not self.use_robust_loss:
                    Sk = np.ones_like(z)
                elif self.use_cellwise:
                    Sk = np.exp(-z)
                else:
                    Sk = np.exp(-np.mean(z, axis=1, keepdims=True))
                # (2) V_k^(t+1) from U_k^(t) and S_k^(t+1)
                USk = U[:, k:k+1] * Sk
                denom_k = np.sum(USk, axis=0)
                numer_k = np.sum(USk * X, axis=0)
                V_new[k] = np.where(denom_k > 1e-300, numer_k / np.maximum(denom_k, 1e-300), V[k])
            V = V_new

            # (3)-(4) Recompute L_bar^(t+1) from V^(t+1) and accumulate dispersions D_bar^(t+1)
            if self.use_feature_weights and self.use_cellwise:
                if self.cluster_specific_weights:
                    D_cd = np.empty((c, d), dtype=np.float64)
                else:
                    D_d = np.zeros(d, dtype=np.float64)

            L_cache = [None] * c
            for k in range(c):
                diff = X - V[k]
                z = (diff * diff) * inv_2sig2
                if not self.use_robust_loss:
                    Lk = z * inv_M
                elif self.use_cellwise:
                    Lk = (1.0 - np.exp(-z)) * inv_M
                else:
                    Lk = (1.0 - np.exp(-np.mean(z, axis=1, keepdims=True))) * mean_inv_M
                L_cache[k] = Lk
                if self.use_feature_weights and self.use_cellwise:
                    if self.cluster_specific_weights:
                        D_cd[k] = (c / n) * (U[:, k] @ Lk)
                    else:
                        D_d += (U[:, k] @ Lk)

            if self.use_feature_weights and self.use_cellwise:
                if self.cluster_specific_weights:
                    W = _log_softmax_neg(D_cd, gam_eff, axis=1)
                else:
                    W = _log_softmax_neg(D_d / n, gam_eff, axis=0)

            # (5) U^(t+1) from V^(t+1) and w^(t+1)
            for k in range(c):
                Lk = L_cache[k]
                wk = W[k] if self.cluster_specific_weights else W
                d_ik[:, k] = Lk @ wk if Lk.shape[1] == d else Lk[:, 0] * float(np.sum(wk))
            U = _log_softmax_neg(d_ik, lam_eff, axis=1)

            # Objective & numerical monotonicity audit (M4)
            obj_new = self._objective(U, d_ik, W, lam_eff, gam_eff)
            inc = obj_new - obj_hist[-1]
            if inc > max_inc:
                max_inc = float(inc)
            if inc > 1e-12:
                violations += 1
            obj_hist.append(obj_new)

            if abs(obj_hist[-2] - obj_new) <= self.tol * (1.0 + abs(obj_hist[-2])):
                self.n_iter_ = it + 1
                break
        else:
            self.n_iter_ = self.max_iter

        self.U_ = U
        self.V_ = V
        self.w_ = W
        self.labels_ = np.argmax(U, axis=1)
        self.obj_history_ = obj_hist
        self.max_obj_increase_ = max_inc
        self.monotone_violations_ = violations
        self.pc_, self.pe_norm_ = partition_fuzziness_metrics(U)

        if not self.cluster_specific_weights:
            w_safe = np.clip(W, 1e-300, 1.0)
            self.weight_entropy_norm_ = float(-np.sum(W * np.log(w_safe)) / np.log(max(d, 2)))
        else:
            w_safe = np.clip(W, 1e-300, 1.0)
            self.weight_entropy_norm_ = float(-np.mean(np.sum(W * np.log(w_safe), axis=1)) / np.log(max(d, 2)))

        return self
