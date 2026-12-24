"""The deployed WFS pipeline, plus its ablation variants.

Stages:
  1. multi-scale weak-form Galerkin design (derivative-free, k = 1)
  2. GLS whitening by the closed-form projected-noise covariance
  3. spike-and-slab collapsed Gibbs
  4. EBIC-refined support enumeration
  5. bootstrap stability filter
  6. OLS debiasing on the final support
plus three interval constructions (posterior equal-tail, naive
post-selection OLS, split-sample selective inference).
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from .bayes import collapsed_gibbs, vi_map
from .library import build_library, Feature
from .refine import bic_refine, bootstrap_stability, ebic, _ols
from .weakform import default_tau_list, gls_whiten, weak_design


DEFAULTS = dict(
    L=3, p=4, gls=False, n_iter=300, n_chains=2, pi_0=0.1,
    n_boot=30, boot_thresh=0.5, ebic_gamma=1.0, bootstrap=True,
    tau_scale=1.0,
    ebic_refine=True, use_vi=False, alpha=0.10, t_min=2.5,
    rel_tol=1e-4,
)


def _column_normalize(A):
    scale = np.linalg.norm(A, axis=0)
    scale[scale < 1e-300] = 1.0
    return A / scale, scale


def _t_backward(A, b, S, t_min=2.5):
    """Backward elimination of statistically insignificant terms after
    OLS debiasing.  Collinear near-cancelling pairs (e.g. x vs sin x on
    small-amplitude data) have variance-inflated standard errors and
    are removed here even when their raw coefficients are large."""
    S = S.copy()
    while S.any():
        idx = np.where(S)[0]
        As = A[:, idx]
        beta = _ols(As, b)
        r = b - As @ beta
        dof = max(As.shape[0] - idx.size, 1)
        s2 = max(float(r @ r) / dof, 1e-300)
        cov = s2 * np.linalg.inv(As.T @ As + 1e-12 * np.eye(idx.size))
        tstat = np.abs(beta) / np.sqrt(np.maximum(np.diag(cov), 1e-300))
        j = int(np.argmin(tstat))
        if tstat[j] >= t_min:
            break
        S[idx[j]] = False
    return S


def _practical_filter(A, b, S, rel_tol=1e-4):
    """Drop selected terms whose contribution to the fitted signal is
    numerically negligible.

    With M in the thousands, a coefficient many orders of magnitude
    below the leading terms can still be *statistically* significant;
    such terms are false positives in every practical sense.  We remove
    term j when  ||xi_j a_j||_2 / ||b||_2 < rel_tol  (default 1e-4,
    i.e. under 0.01% of the target).  Applied identically to WFS
    and to the baselines' post-processing."""
    S = S.copy()
    if not S.any():
        return S
    idx = np.where(S)[0]
    beta = _ols(A[:, idx], b)
    nb = np.linalg.norm(b) + 1e-300
    contrib = np.array([np.linalg.norm(beta[k] * A[:, j])
                        for k, j in enumerate(idx)]) / nb
    S[idx[contrib < rel_tol]] = False
    return S


def _ols_intervals(A, b, S, alpha):
    """Naive post-selection OLS equal-tail intervals on support S."""
    from scipy.stats import norm
    idx = np.where(S)[0]
    P = S.size
    lo = np.zeros(P)
    hi = np.zeros(P)
    if idx.size == 0:
        return lo, hi
    As = A[:, idx]
    beta = _ols(As, b)
    r = b - As @ beta
    dof = max(As.shape[0] - idx.size, 1)
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(As.T @ As + 1e-12 * np.eye(idx.size))
    z = norm.ppf(1 - alpha / 2)
    half = z * np.sqrt(np.diag(cov))
    lo[idx] = beta - half
    hi[idx] = beta + half
    return lo, hi


def _eiv_intervals(A, b, S, alpha, Fac, sigma_abs, scale):
    """Post-selection OLS intervals inflated by the design-side
    (errors-in-variables) covariance."""
    from scipy.stats import norm
    from .eiv import eiv_interval_inflation
    idx = np.where(S)[0]
    P = S.size
    lo = np.zeros(P)
    hi = np.zeros(P)
    if idx.size == 0:
        return lo, hi
    As = A[:, idx]
    beta = _ols(As, b)
    r = b - As @ beta
    dof = max(As.shape[0] - idx.size, 1)
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(As.T @ As + 1e-12 * np.eye(idx.size))
    xi_full = np.zeros(P)
    xi_full[idx] = beta
    extra = eiv_interval_inflation(A, S, xi_full, Fac, sigma_abs)
    if extra.shape == cov.shape:
        cov = cov + extra
    z = norm.ppf(1 - alpha / 2)
    half = z * np.sqrt(np.maximum(np.diag(cov), 0.0))
    lo[idx] = beta - half
    hi[idx] = beta + half
    return lo, hi


def fit_equation(A_raw, b_raw, S_noise, seed=0, opts=None,
                 eiv_pack=None) -> Dict:
    """Run the deployed pipeline on one weak-form regression system.

    A_raw : (K, P) design; b_raw : (K,) target; S_noise : (K, N) noise
    structure (None disables GLS whitening).
    Returns a dict with the deployed support, coefficients, MAP support,
    inclusion probabilities and all three interval constructions
    (in ORIGINAL coefficient units).
    """
    opts = {**DEFAULTS, **(opts or {})}
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    if opts["gls"] and S_noise is not None:
        A, b, _ = gls_whiten(A_raw, b_raw, S_noise)
    else:
        A, b = A_raw.copy(), b_raw.copy()

    An, scale = _column_normalize(A)
    P = An.shape[1]

    # ---- stage 3: collapsed Gibbs (or VI fast path) -------------------
    if opts["use_vi"]:
        z_samples, xi_draws, info = vi_map(An, b, pi_0=opts["pi_0"])
    else:
        z_samples, xi_draws, info = collapsed_gibbs(
            An, b, pi_0=opts["pi_0"], n_iter=opts["n_iter"],
            n_chains=opts["n_chains"], seed=seed,
        )
    map_S = info["map_z"].copy()

    # ---- stage 4: EBIC refinement ------------------------------------
    if opts["ebic_refine"]:
        S_hat, _ = bic_refine(z_samples, An, b, gamma=opts["ebic_gamma"])
    else:
        S_hat = map_S.copy()

    # ---- stage 5: bootstrap stability (GPU-batched when available) ---
    if opts["bootstrap"] and S_hat.any():
        from .bayes_gpu import gpu_available, bootstrap_stability_gpu
        freq = None
        if opts.get("use_gpu", True) and gpu_available():
            try:
                freq = bootstrap_stability_gpu(
                    An, b, n_boot=opts["n_boot"], pi_0=opts["pi_0"],
                    gamma=opts["ebic_gamma"], seed=seed + 1,
                )
            except Exception:
                freq = None
        if freq is None:
            freq = bootstrap_stability(
                An, b, n_boot=opts["n_boot"], pi_0=opts["pi_0"],
                gamma=opts["ebic_gamma"], seed=seed + 1,
            )
        S_hat = S_hat & (freq >= opts["boot_thresh"])

    # ---- stage 6: OLS debias with significance pruning ---------------
    if S_hat.any():
        S_hat = _t_backward(An, b, S_hat, t_min=opts.get("t_min", 2.5))
    if S_hat.any():
        S_hat = _practical_filter(An, b, S_hat,
                                  rel_tol=opts.get("rel_tol", 1e-4))
    xi = np.zeros(P)
    if S_hat.any():
        xi[S_hat] = _ols(An[:, S_hat], b)

    # ---- intervals (all mapped back to original units) ---------------
    alpha = opts["alpha"]
    qlo, qhi = np.quantile(xi_draws, [alpha / 2, 1 - alpha / 2], axis=0) \
        if xi_draws.shape[0] else (np.zeros(P), np.zeros(P))
    olo, ohi = _ols_intervals(An, b, S_hat, alpha)
    if eiv_pack is not None and opts.get("eiv", True):
        Fac_n, sigma_abs = eiv_pack
        elo, ehi = _eiv_intervals(An, b, S_hat, alpha, Fac_n, sigma_abs,
                                  scale)
    else:
        elo, ehi = olo.copy(), ohi.copy()

    # split-sample selective inference: select on half 1, infer on half 2
    K = An.shape[0]
    perm = rng.permutation(K)
    h1, h2 = perm[: K // 2], perm[K // 2:]
    zs1, _, _ = collapsed_gibbs(An[h1], b[h1], pi_0=opts["pi_0"],
                                n_iter=150, n_chains=1, seed=seed + 2,
                                n_draws=0)
    S_split, _ = bic_refine(zs1, An[h1], b[h1], gamma=opts["ebic_gamma"])
    slo, shi = _ols_intervals(An[h2], b[h2], S_split, alpha)
    xi_split = np.zeros(P)
    if S_split.any():
        xi_split[S_split] = _ols(An[h2][:, S_split], b[h2])

    out = dict(
        support=S_hat, coef=xi / scale,
        map_support=map_S, incl_prob=info.get("incl_prob", np.zeros(P)),
        ci_post=(qlo / scale, qhi / scale),
        ci_ols=(olo / scale, ohi / scale),
        ci_split=(slo / scale, shi / scale),
        ci_eiv=(elo / scale, ehi / scale),
        split_support=S_split, coef_split=xi_split / scale,
        runtime=time.perf_counter() - t0,
        sigma2=info.get("sigma2", np.nan),
    )
    return out


def wfs_ode(t, X, sys, sigma_rel, seed, opts=None) -> List[Dict]:
    """Identify every equation of `sys` from noisy observations X."""
    opts = {**DEFAULTS, **(opts or {})}
    d_obs = X.shape[1]
    spec = dict(sys.lib)
    spec["omega"] = sys.omega
    spec["target_order"] = 2 if sys.second_order else 1
    feats = build_library(spec, d_obs)
    names = [f.name for f in feats]
    tau_list = default_tau_list(sys.T, L=opts["L"],
                                scale=opts["tau_scale"])
    results = []
    n_eq = 1 if sys.second_order else d_obs
    order = 2 if sys.second_order else 1
    for e in range(n_eq):
        A, b, S, _ = weak_design(feats, t, X, target_channel=e,
                                 target_order=order, tau_list=tau_list,
                                 p=opts["p"])
        pack = None
        if opts.get("eiv", True):
            from .eiv import design_noise_blocks
            sig_abs = float(sigma_rel * X[:, e].std()) if sigma_rel > 0 else 0.0
            if sig_abs > 0:
                Bias, Fac = design_noise_blocks(feats, t, X, tau_list,
                                                sig_abs, p=opts["p"])
                # The delta method is a small-sigma expansion: apply the
                # O(sigma^2) design debiasing only to columns where it is
                # genuinely a perturbation.  Where sigma^2 phi'' is
                # comparable to the column itself (libraries whose
                # coefficients span many orders of magnitude, e.g. the
                # Oregonator) the expansion is invalid and "correcting"
                # with it corrupts the design; we detect that and skip.
                cn = np.linalg.norm(A, axis=0)
                bn = np.linalg.norm(Bias, axis=0)
                ok = bn <= opts.get("eiv_tol", 0.05) * np.maximum(cn, 1e-300)
                A = A - Bias * ok[None, :]        # validated debiasing
                cs = np.linalg.norm(A, axis=0)
                cs[cs < 1e-300] = 1.0
                pack = ([F / c for F, c in zip(Fac, cs)], sig_abs)
        r = fit_equation(A, b, S if opts["gls"] else None,
                         seed=seed + 101 * e, opts=opts, eiv_pack=pack)
        r["names"] = names
        results.append(r)
    return results


def bayes_sindy(t, X, sys, sigma_rel, seed, opts=None) -> List[Dict]:
    """Strong-form ablation: identical Gibbs+EBIC+bootstrap+OLS pipeline
    run on the pointwise design with Savitzky-Golay derivatives (the
    'weak form removed' row of the ablation table)."""
    from .baselines import _strong_system

    opts = {**DEFAULTS, **(opts or {}), "gls": False}
    n_eq = 1 if sys.second_order else X.shape[1]
    results = []
    for e in range(n_eq):
        A, b, names = _strong_system(t, X, sys, sigma_rel, e, dict(sys.lib))
        r = fit_equation(A, b, None, seed=seed + 101 * e, opts=opts)
        r["names"] = names
        results.append(r)
    return results
