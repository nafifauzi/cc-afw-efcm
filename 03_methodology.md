# Mathematical Formulation & Theoretical Analysis (Major Revision — Phase R1)

**Proposed Method:** Cellwise Correntropy-Driven Adaptive Feature-Weighted Entropy-Regularized Fuzzy $c$-Means (**CC-AFW-EFCM**)

> **Revision R1 Summary:** Resolves Reviewer Major Concerns M1–M4, M10, M12 and Minor Concerns 1–5:
> - Eliminated all symbol collisions: HQ dual potential $\phi_{\mathrm{HQ}}(s)$, coordinate score $\psi_j(r)$, marginal dispersion $M_j$ with floor $\delta_M$, iteration count $T$, convergence tolerance $\tau$, weight Lagrange multiplier $\nu$, PFCM exponent $\eta$, scale zero-guard $\epsilon_{\mathrm{scale}}$.
> - Corrected Proposition 1(b) explicitly separating the vanishing-floor asymptotic limit ($\delta_M(\kappa) = o(\kappa^{-2})$ recovering median-centered squared deviations) from the fixed-floor regime ($\delta_M > 0$ where the floor binds for large $\kappa$ and collapses the data term).
> - Restated Theorem 2(b) honestly as a **one-step perturbation bound** for the $\mathbf{w}$-update that incorporates data-dependent shifts in $\hat{s}_j$ and $M_j$, paired with empirical measurement of converged $\max_j |\ln(w_j^{\text{contam}}/w_j^{\text{clean}})|$.
> - Corrected Theorem 2(a) to a **bounded redescending coordinate score** and replaced "complete cellwise isolation" with the exact **conditional asymptotic isolation** proof (softmax cancellation when a corrupted cell saturates across all clusters).
> - Strengthened Theorem 1 with explicit objective-vs-surrogate block attribution, a Zangwill/Kurdyka–Łojasiewicz stationarity remark, and aligned superscript indexing between Eqs. (10)–(14) and Algorithm 1.
> - Added Partition Coefficient (PC) and Normalized Partition Entropy (PE) tracking to assess genuine fuzziness vs. near-crisp memberships across $\lambda$.

---

## 1. Clash-Free Notation & Preliminaries

| Symbol | Domain / Type | Definition |
|---|---|---|
| $\mathbf{X} = [x_{ij}]$ | $\mathbb{R}^{n \times d}$ | Data matrix ($n$ samples, $d$ features) |
| $c$ | $\{2,\dots,n-1\}$ | Number of fuzzy clusters |
| $\mathbf{U} = [u_{ik}]$ | $\mathcal{U} \subset (0,1)^{n \times c}$ | Fuzzy membership matrix ($\sum_{k=1}^c u_{ik} = 1$) |
| $\mathbf{V} = [v_{kj}]$ | $\mathbb{R}^{c \times d}$ | Cluster prototype matrix |
| $\mathbf{w} = (w_1,\dots,w_d)^\top$ | $\Delta^{d-1} \subset (0,1)^d$ | Global adaptive feature-weight vector ($\sum_{j=1}^d w_j = 1$) |
| $\mathbf{S} = [s_{ikj}]$ | $(0,1]^{n \times c \times d}$ | Half-Quadratic auxiliary cellwise reliability tensor |
| $m_j, \hat{s}_j$ | $\mathbb{R}, \mathbb{R}_{>0}$ | Coordinate median and high-breakdown per-feature scale |
| $\kappa, \sigma_j$ | $\mathbb{R}_{>0}$ | Bandwidth multiplier and coordinate bandwidth $\sigma_j = \kappa \hat{s}_j$ |
| $M_j^{\mathrm{raw}}, M_j, \delta_M$ | $\mathbb{R}_{>0}$ | Raw marginal correntropy dispersion, floored $M_j = \max(M_j^{\mathrm{raw}}, \delta_M)$, floor $\delta_M$ |
| $\lambda, \gamma$ | $\mathbb{R}_{>0}$ | Membership and feature-weight Shannon entropy temperatures |
| $\phi_{\mathrm{HQ}}(s)$ | $(0,1] \to \mathbb{R}_{\ge 0}$ | Half-Quadratic convex dual potential $\phi_{\mathrm{HQ}}(s) = s \ln s - s + 1$ |
| $\psi_j(r)$ | $\mathbb{R} \to \mathbb{R}$ | Coordinate score function $\psi_j(r) = \partial \bar{\rho}_j(r)/\partial r$ |
| $T, T_{\max}, \tau$ | $\mathbb{N}, \mathbb{N}, \mathbb{R}_{>0}$ | Iteration count, iteration cap, relative convergence tolerance |
| $\nu$ | $\mathbb{R}$ | Lagrange multiplier for simplex constraint $\sum_{j=1}^d w_j = 1$ |
| $\varepsilon$ | $[0, 0.5)$ | Per-feature cellwise contamination fraction |
| $\epsilon_{\mathrm{scale}}, \epsilon_{\mathrm{std}}$ | $10^{-8}, 10^{-6}$ | Zero-MAD/IQR fallback and std lower-bound guards |

---

## 2. Scale Calibration, Marginal Normalization, and Unified Objective

For each feature $j \in \{1, \dots, d\}$, compute coordinate median $m_j = \operatorname{median}_{1 \le r \le n}(x_{rj})$ and consistency-corrected MAD:
$$\hat{s}_j^{\mathrm{MAD}} = 1.4826 \cdot \operatorname{median}_{1 \le i \le n} |x_{ij} - m_j|, \tag{1}$$
which has a 50% breakdown point for the marginal scale estimator itself (distinct from the breakdown of the full non-convex clustering estimator). For sparse or discrete coordinates where $\hat{s}_j^{\mathrm{MAD}} < \epsilon_{\mathrm{scale}} = 10^{-8}$, we fall back deterministically to $\hat{s}_j^{\mathrm{IQR}} = (Q_{0.75,j} - Q_{0.25,j})/1.34898$ and then to $\max(\hat{s}_j^{\mathrm{std}}, \epsilon_{\mathrm{std}})$ ($\epsilon_{\mathrm{std}} = 10^{-6}$):
$$\hat{s}_j = \begin{cases}
\hat{s}_j^{\mathrm{MAD}}, & \text{if } \hat{s}_j^{\mathrm{MAD}} \ge \epsilon_{\mathrm{scale}}, \\
\hat{s}_j^{\mathrm{IQR}}, & \text{else if } \hat{s}_j^{\mathrm{IQR}} \ge \epsilon_{\mathrm{scale}}, \\
\max(\hat{s}_j^{\mathrm{std}}, \epsilon_{\mathrm{std}}), & \text{otherwise.}
\end{cases} \tag{2}$$
With $\sigma_j = \kappa \hat{s}_j$ and raw cellwise Welsch/correntropy loss $\tilde{\rho}_{\sigma_j}(r) = 1 - \exp(-r^2/(2\sigma_j^2)) \in [0, 1)$, we precompute the unsupervised marginal correntropy dispersion:
$$M_j^{\mathrm{raw}} = \frac{1}{n} \sum_{i=1}^{n} \tilde{\rho}_{\sigma_j}(x_{ij} - m_j), \qquad M_j = \max(M_j^{\mathrm{raw}}, \delta_M), \tag{3}$$
and define the marginally normalized cellwise correntropy loss:
$$\bar{\rho}_j(r) = \frac{\tilde{\rho}_{\sigma_j}(r)}{M_j} = \frac{1 - \exp\!\left(-r^2 / (2\sigma_j^2)\right)}{M_j} \in \left[0, \frac{1}{M_j}\right). \tag{4}$$
Whenever $M_j^{\mathrm{raw}} > \delta_M$, a trivial single-prototype fit at $v_{kj} = m_j$ yields $\frac{1}{n}\sum_{i=1}^n \bar{\rho}_j(x_{ij} - m_j) = 1$ (note that because $m_j$ only approximates the exact Welsch M-location, an uninformative feature can attain slightly below $1$ at optimal prototypes).

Fixing $(\sigma_j, M_j)_{j=1}^d$ before optimization, CC-AFW-EFCM minimizes:
$$\mathcal{J}(\mathbf{U}, \mathbf{V}, \mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik} \sum_{j=1}^{d} w_j \bar{\rho}_j(x_{ij} - v_{kj}) + \frac{\lambda}{n}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik}\ln u_{ik} + \gamma \sum_{j=1}^{d} w_j \ln w_j. \tag{5}$$

---

## 3. Multiplicative Half-Quadratic Formulation & Aligned Block Updates

Following multiplicative half-quadratic theory (Geman & Yang, 1995; Nikolova & Ng, 2005; He et al., 2011), we derive the exact convex conjugate of the concave function $\varphi(z) = 1 - e^{-z}$ ($z \ge 0$). Defining the convex function $f(z) = -\varphi(z) = e^{-z} - 1$, its Legendre–Fenchel conjugate for $y = -s \in [-1, 0)$ is:
$$f^*(-s) = \sup_{z \ge 0} \left\{ -s z - (e^{-z} - 1) \right\} = s \ln s - s + 1 =: \phi_{\mathrm{HQ}}(s), \quad s \in (0, 1],$$
attained uniquely at $z = -\ln s \iff s = e^{-z}$. By Fenchel–Moreau biconjugacy ($f(z) = \sup_{s \in (0,1]} \{-s z - \phi_{\mathrm{HQ}}(s)\}$), negating both sides yields the exact variational identity:
$$\varphi(z) = 1 - e^{-z} = \min_{s \in (0, 1]} \left\{ s z + \phi_{\mathrm{HQ}}(s) \right\}, \qquad s^*(z) = e^{-z}. \tag{6}$$

Substituting (6) with $z_{ikj} = (x_{ij} - v_{kj})^2/(2\sigma_j^2)$ defines the augmented Half-Quadratic objective:
$$\tilde{\mathcal{J}}(\mathbf{U}, \mathbf{V}, \mathbf{w}, \mathbf{S}) = \frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik}\sum_{j=1}^{d} \frac{w_j}{M_j}\left[ s_{ikj}\frac{(x_{ij}-v_{kj})^2}{2\sigma_j^2} + \phi_{\mathrm{HQ}}(s_{ikj}) \right] + \frac{\lambda}{n}\sum_{i,k} u_{ik}\ln u_{ik} + \gamma\sum_{j} w_j \ln w_j. \tag{7}$$

### Aligned Superscript Sequence (Iteration $t = 0, 1, \dots, T_{\max}-1$)
Given $(\mathbf{U}^{(t)}, \mathbf{V}^{(t)}, \mathbf{w}^{(t)})$:
1. **$\mathbf{S}$-step (minimizing $\tilde{\mathcal{J}}$ over $\mathbf{S}$ given $\mathbf{V}^{(t)}$):**
   $$s_{ikj}^{(t+1)} = \exp\!\left(-\frac{(x_{ij} - v_{kj}^{(t)})^2}{2\sigma_j^2}\right) \in (0, 1]. \tag{8}$$
2. **$\mathbf{V}$-step (minimizing $\tilde{\mathcal{J}}$ over $\mathbf{V}$ given $\mathbf{U}^{(t)}, \mathbf{S}^{(t+1)}$):**
   $$v_{kj}^{(t+1)} = \frac{\sum_{i=1}^{n} u_{ik}^{(t)} s_{ikj}^{(t+1)} x_{ij}}{\sum_{i=1}^{n} u_{ik}^{(t)} s_{ikj}^{(t+1)}}. \tag{9}$$
3. **$\mathbf{w}$-step (minimizing $\mathcal{J}$ over $\mathbf{w}$ given $\mathbf{U}^{(t)}, \mathbf{V}^{(t+1)}$):**
   Evaluate $\bar{\ell}_{ikj}^{(t+1)} = \bar{\rho}_j(x_{ij} - v_{kj}^{(t+1)})$ and normalized bounded dispersions
   $$\bar{D}_j^{(t+1)} = \frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik}^{(t)} \bar{\ell}_{ikj}^{(t+1)} \in \left[0, \frac{1}{M_j}\right), \tag{10}$$
   and solve $\frac{\partial}{\partial w_j}[\sum_l w_l \bar{D}_l^{(t+1)} + \gamma \sum_l w_l \ln w_l + \nu(\sum_l w_l - 1)] = 0$:
   $$w_j^{(t+1)} = \frac{\exp(-\bar{D}_j^{(t+1)} / \gamma)}{\sum_{l=1}^{d} \exp(-\bar{D}_l^{(t+1)} / \gamma)}. \tag{11}$$
4. **$\mathbf{U}$-step (minimizing $\mathcal{J}$ over $\mathbf{U}$ given $\mathbf{V}^{(t+1)}, \mathbf{w}^{(t+1)}$):**
   Compute $\bar{d}_{ik}^{(t+1)} = \sum_{j=1}^{d} w_j^{(t+1)} \bar{\ell}_{ikj}^{(t+1)}$ and set
   $$u_{ik}^{(t+1)} = \frac{\exp(-\bar{d}_{ik}^{(t+1)} / \lambda)}{\sum_{h=1}^{c} \exp(-\bar{d}_{ih}^{(t+1)} / \lambda)}. \tag{12}$$

Algorithm 1 implements Steps 1–4 in this **exact** superscript order (no index shift!).

---

## 4. Corrected Theoretical Properties

### Theorem 1 (Monotone Objective Descent and Limit-Point Stationarity)
For fixed $\lambda > 0, \gamma > 0, \sigma_j > 0, M_j \ge \delta_M > 0$, the alternating sequence $\{(\mathbf{U}^{(t)}, \mathbf{V}^{(t)}, \mathbf{w}^{(t)})\}_{t=0}^\infty$ generated by (8)–(12) satisfies:
1. **Monotone objective descent:** $\mathcal{J}(\mathbf{U}^{(t+1)}, \mathbf{V}^{(t+1)}, \mathbf{w}^{(t+1)}) \le \mathcal{J}(\mathbf{U}^{(t)}, \mathbf{V}^{(t)}, \mathbf{w}^{(t)})$ for all $t \ge 0$, converging to a finite limit $\mathcal{J}^* \ge -\lambda \ln c - \gamma \ln d$. Specifically, the $\mathbf{S}$- and $\mathbf{V}$-steps strictly majorize and minimize the quadratic surrogate $\tilde{\mathcal{J}}$, while the $\mathbf{w}$- and $\mathbf{U}$-steps directly minimize the strictly convex subproblems of $\mathcal{J}$.
2. **Bounded iterates & limit-point stationarity:** Every prototype $v_{kj}^{(t)}$ is a convex combination of $\{x_{1j}, \dots, x_{nj}\}$, so $\mathbf{V}^{(t)}$ stays in the compact coordinate bounding box $[\min_i x_{ij}, \max_i x_{ij}]^c$. Since $\bar{\ell}_{ikj} \in [0, 1/M_{\min})$, $\bar{d}_{ik}$ and $\bar{D}_j$ are uniformly bounded, keeping $u_{ik}^{(t)}$ and $w_j^{(t)}$ bounded strictly away from $0$ in a compact interior subset of $\mathcal{U} \times \Delta^{d-1}$. Because $\mathcal{J}$ is real-analytic on this open domain and each block subproblem has a unique minimizer, every accumulation point of $\{(\mathbf{U}^{(t)}, \mathbf{V}^{(t)}, \mathbf{w}^{(t)})\}$ is a stationary point of $\mathcal{J}$ (by Zangwill's convergence theorem; non-convexity implies convergence to a stationary point rather than necessarily a global minimum).

### Theorem 2 (Bounded Redescending Coordinate Score, Conditional Isolation, and One-Step Weight Sensitivity)
**(a) Bounded redescending score & conditional asymptotic isolation:**
1. The coordinate-wise loss derivative (score function) $\psi_j(r) = \frac{\partial \bar{\rho}_j(r)}{\partial r} = \frac{r}{M_j \sigma_j^2} \exp(-r^2/(2\sigma_j^2))$ satisfies $\sup_r |\psi_j(r)| = (M_j \sigma_j \sqrt{e})^{-1} < \infty$ (attained at $|r| = \sigma_j$) and $\lim_{|r|\to\infty} \psi_j(r) = 0$. (Note: $\psi_j$ is the loss score function, not the Hampel influence function of the coupled fixed-point estimator $(\mathbf{v}_k, \mathbf{w})$.)
2. **Conditional asymptotic cellwise isolation:** While $\partial s_{ikl}/\partial x_{ij} = 0$ for $l \ne j$, a corrupted entry $x_{ij}$ still enters $\bar{d}_{ik}$ and thus couples into $u_{ik}$ and other coordinates $v_{kl}$. Isolation holds asymptotically when $|x_{ij} - v_{kj}|/\sigma_j \to \infty$ simultaneously for *all* clusters $k \in \{1,\dots,c\}$: then $\bar{\rho}_j(x_{ij} - v_{kj}) = \frac{1}{M_j} - o(1)$ uniformly across $k$, so the additive constant $w_j / M_j$ cancels from the softmax ratio:
   $$u_{ik} = \frac{\exp\!\left(-\frac{1}{\lambda}\left[\sum_{l \ne j} w_l \bar{\rho}_l(x_{il} - v_{kl}) + \frac{w_j}{M_j} - o(1)\right]\right)}{\sum_{h=1}^c \exp\!\left(-\frac{1}{\lambda}\left[\sum_{l \ne j} w_l \bar{\rho}_l(x_{il} - v_{hl}) + \frac{w_j}{M_j} - o(1)\right]\right)} \longrightarrow \frac{\exp\!\left(-\frac{1}{\lambda}\sum_{l \ne j} w_l \bar{\rho}_l(x_{il} - v_{kl})\right)}{\sum_{h=1}^c \exp\!\left(-\frac{1}{\lambda}\sum_{l \ne j} w_l \bar{\rho}_l(x_{il} - v_{hl})\right)},$$
   which depends strictly on the $(d-1)$ clean coordinates of $\mathbf{x}_i$.

**(b) One-step perturbation bound for the $\mathbf{w}$-update (accounting for data-dependent $\hat{s}_j$ and $M_j$):**
Fix $(\mathbf{U}, \mathbf{V})$. Let $\mathbf{X}'$ be obtained from $\mathbf{X}$ by arbitrarily corrupting at most $\lfloor \varepsilon n \rfloor$ entries in each feature $j$ ($\varepsilon \in [0, 0.5)$), inducing perturbed scales $(\sigma'_j, M'_j)$ and loss $\bar{\rho}'_j$. Define the inlier-loss shift envelope $\zeta_j = \sup_{r \in \mathbb{R}} |\bar{\rho}'_j(r) - \bar{\rho}_j(r)|$ and $M_{\min}^{\mathrm{eff}} = \min_j \min(M_j, M'_j) \ge \delta_M > 0$. Then the one-step dispersion shift and weight ratio satisfy:
$$|\bar{D}'_j - \bar{D}_j| \le (1-\varepsilon)\zeta_j + \frac{\varepsilon}{M_{\min}^{\mathrm{eff}}} =: \Delta_j, \qquad \exp\!\left(-\frac{2\Delta_{\max}}{\gamma}\right) \le \frac{w'_j}{w_j} \le \exp\!\left(\frac{2\Delta_{\max}}{\gamma}\right), \tag{13}$$
where $\Delta_{\max} = \max_j \Delta_j$. (When $(\sigma_j, M_j)$ are held fixed, $\zeta_j = 0$ and $\Delta_{\max} = \varepsilon / M_{\min}$.)

*Honest Scope Note:* Theorem 2(b) is a one-step sensitivity bound for fixed $(\mathbf{U}, \mathbf{V})$, not a converged estimator stability theorem. Because $\exp(2\Delta_{\max}/\gamma)$ can be large ($O(10^2\text{--}10^6)$ at $\varepsilon=0.10, \gamma=0.25$), Eq. (13) serves strictly as a non-collapse guarantee distinguishing bounded losses from unbounded quadratic dispersion ($w'_j \to 0$ as $|x'_{i^* j}| \to \infty$), whereas practical stability at convergence is evaluated empirically via $\max_j |\ln(w_j^{\mathrm{contam}}/w_j^{\mathrm{clean}})|$.

### Proposition 1 (Coordinate Affine Equivariance and Large-Bandwidth Behavior)
1. **Affine equivariance (on the non-degenerate branch):** Under any invertible diagonal affine map $\tilde{x}_{ij} = a_j x_{ij} + b_j$ ($a_j \ne 0, b_j \in \mathbb{R}$), provided rescaling does not cross the zero-guard branch thresholds $\epsilon_{\mathrm{scale}}, \epsilon_{\mathrm{std}}$ in (2), $\hat{s}_j(\tilde{\mathbf{X}}) = |a_j|\hat{s}_j(\mathbf{X})$, $m_j(\tilde{\mathbf{X}}) = a_j m_j(\mathbf{X}) + b_j$, $M_j(\tilde{\mathbf{X}}) = M_j(\mathbf{X})$, and $\bar{\rho}_j(\tilde{x}_{ij} - \tilde{v}_{kj}) = \bar{\rho}_j(x_{ij} - v_{kj})$ for $\tilde{v}_{kj} = a_j v_{kj} + b_j$. Consequently, the HQ iterates $(\mathbf{U}^{(t)}, \mathbf{w}^{(t)})$ are invariant whenever initialization $\mathbf{V}^{(0)}$ is affine-equivariant.
2. **Large-bandwidth behavior ($\kappa \to \infty$):** Assume finite second moments and $\sum_{r=1}^n (x_{rj}-m_j)^2 > 0$.
   - **(i) Vanishing floor ($\delta_M(\kappa) = o(\kappa^{-2})$):** For sufficiently large $\kappa$, $M_j^{\mathrm{raw}}(\kappa) = \frac{1}{2\kappa^2 \hat{s}_j^2}\left(\frac{1}{n}\sum_{r=1}^n (x_{rj}-m_j)^2\right) + O(\kappa^{-4}) > \delta_M(\kappa)$, so the floor is inactive and
     $$\lim_{\kappa \to \infty} \bar{\rho}_j(x_{ij} - v_{kj}) = \frac{(x_{ij} - v_{kj})^2}{\frac{1}{n}\sum_{r=1}^{n} (x_{rj} - m_j)^2}, \tag{14}$$
     recovering entropy-regularized feature-weighted FCM normalized by **median-centered mean squared deviation** (not mean-centered sample variance).
   - **(ii) Fixed positive floor ($\delta_M > 0$ constant):** For any fixed dataset, since $M_j^{\mathrm{raw}}(\kappa) = O(\kappa^{-2}) \to 0$, the floor $M_j = \delta_M$ inevitably binds for all sufficiently large $\kappa$. Once active, $\bar{\rho}_j(r) = \tilde{\rho}_{\kappa \hat{s}_j}(r)/\delta_M \to 0$, causing the data fidelity term in (5) to vanish and driving $(\mathbf{U}, \mathbf{w})$ toward uniform distributions $(1/c, \dots, 1/c)$ and $(1/d, \dots, 1/d)$.

---

## 5. Fuzziness Diagnostics (M12)
To evaluate whether CC-AFW-EFCM maintains genuinely fuzzy partitions or collapses to near-crisp assignments at a given $\lambda$, we compute Bezdek's **Partition Coefficient** and **Normalized Partition Entropy**:
$$\mathrm{PC}(\mathbf{U}) = \frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik}^2 \in \left[\frac{1}{c}, 1\right], \qquad \mathrm{PE}_{\mathrm{norm}}(\mathbf{U}) = -\frac{1}{n \ln c}\sum_{i=1}^{n}\sum_{k=1}^{c} u_{ik} \ln u_{ik} \in [0, 1].$$
Values near $\mathrm{PC} = 1, \mathrm{PE}_{\mathrm{norm}} = 0$ indicate near-crisp memberships; intermediate values indicate genuine fuzzy overlap. Both are logged across all experiments and across a dedicated $\lambda$ fuzziness sweep in Phase R2.
