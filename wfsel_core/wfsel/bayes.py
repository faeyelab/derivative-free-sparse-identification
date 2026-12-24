"""Spike-and-slab Bayesian regression with collapsed Gibbs.

Posterior structure:

  z_j  ~ Bernoulli(pi_0)              (inclusion indicator)
  xi_j | z_j = 1 ~ N(0, tau_0^2)      (slab)
  xi_j | z_j = 0  =  0                (spike)
  y    | xi      ~  N(Phi xi, sigma^2 I)

Compared to the naive implementation, all marginal likelihoods are
computed from the precomputed Gram matrix Phi^T Phi, so a single
inclusion flip costs O(s^3) instead of O(K s^2).

Additions:
  * the exact MAP support visited during sampling is tracked and
    returned, so that the agreement between the MAP and the deployed support can be reported;
  * posterior draws of xi (including model uncertainty) are returned
    so that genuine equal-tail credible intervals can be formed.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class _Marginal:
    """Closed-form log p(y | S) from precomputed sufficient statistics."""

    def __init__(self, Phi: np.ndarray, y: np.ndarray,
                 sigma2: float, tau02: float):
        self.Gram = Phi.T @ Phi
        self.xty = Phi.T @ y
        self.yty = float(y @ y)
        self.K = Phi.shape[0]
        self.P = Phi.shape[1]
        self.sigma2 = sigma2
        self.tau02 = tau02
        self._base = -0.5 * self.K * np.log(2.0 * np.pi * sigma2)

    def logp(self, idx: np.ndarray) -> float:
        s = idx.size
        if s == 0:
            return self._base - 0.5 * self.yty / self.sigma2
        G = self.Gram[np.ix_(idx, idx)] / self.sigma2 + \
            np.eye(s) / self.tau02
        try:
            c, low = cho_factor(G, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf
        logdet = 2.0 * np.sum(np.log(np.diag(c)))
        rhs = self.xty[idx] / self.sigma2
        mean = cho_solve((c, low), rhs, check_finite=False)
        quad = self.yty / self.sigma2 - float(rhs @ mean)
        return (self._base - 0.5 * quad - 0.5 * s * np.log(self.tau02)
                - 0.5 * logdet)

    def cond_mean_cov(self, idx: np.ndarray):
        s = idx.size
        G = self.Gram[np.ix_(idx, idx)] / self.sigma2 + np.eye(s) / self.tau02
        c, low = cho_factor(G, check_finite=False)
        mean = cho_solve((c, low), self.xty[idx] / self.sigma2,
                         check_finite=False)
        cov = cho_solve((c, low), np.eye(s), check_finite=False)
        return mean, cov


def estimate_sigma2(Phi: np.ndarray, y: np.ndarray) -> float:
    P = Phi.shape[1]
    ridge = np.linalg.solve(Phi.T @ Phi + 1e-6 * np.eye(P), Phi.T @ y)
    resid = y - Phi @ ridge
    return float(max(np.var(resid), 1e-10 * max(np.var(y), 1e-300), 1e-300))


def collapsed_gibbs(
    Phi: np.ndarray,
    y: np.ndarray,
    pi_0: float = 0.1,
    tau_0: float | None = None,
    n_iter: int = 300,
    n_chains: int = 2,
    sigma2: float | None = None,
    seed: int = 0,
    n_draws: int = 200,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Multi-chain collapsed Gibbs over the inclusion vector z.

    Returns
    -------
    z_samples : (n_chains, n_kept, P) bool, post burn-in samples.
    xi_draws  : (n_draws, P) posterior draws of the coefficient vector
                (zero where z_j = 0), for equal-tail credible intervals.
    info      : dict with sigma2, MAP support, MAP logp, inclusion probs.
    """
    K, P = Phi.shape
    rng = np.random.default_rng(seed)
    if sigma2 is None:
        sigma2 = estimate_sigma2(Phi, y)
    if tau_0 is None:
        tau_0 = max(1.0, float(np.linalg.norm(y)))
    marg = _Marginal(Phi, y, sigma2, tau_0 ** 2)

    burn = n_iter // 2
    kept = n_iter - burn
    z_samples = np.zeros((n_chains, kept, P), dtype=bool)
    log_prior_in = np.log(pi_0)
    log_prior_out = np.log1p(-pi_0)

    best_lp = -np.inf
    best_z = np.zeros(P, dtype=bool)
    draw_pool = []

    for c in range(n_chains):
        z = rng.random(P) < pi_0
        for it in range(n_iter):
            order = rng.permutation(P)
            for j in order:
                z[j] = True
                lp_in = marg.logp(np.where(z)[0]) + \
                    int(z.sum()) * log_prior_in + \
                    int(P - z.sum()) * log_prior_out
                z[j] = False
                lp_out = marg.logp(np.where(z)[0]) + \
                    int(z.sum()) * log_prior_in + \
                    int(P - z.sum()) * log_prior_out
                m = max(lp_in, lp_out)
                p_in = np.exp(lp_in - m)
                z[j] = rng.random() < p_in / (p_in + np.exp(lp_out - m))
            lp = lp_in if z[j] else lp_out
            if lp > best_lp:
                best_lp = lp
                best_z = z.copy()
            if it >= burn:
                z_samples[c, it - burn] = z
                if z.any():
                    idx = np.where(z)[0]
                    mean, cov = marg.cond_mean_cov(idx)
                    draw_pool.append((idx, mean, cov))

    # posterior draws of xi with model uncertainty
    xi_draws = np.zeros((n_draws, P))
    if draw_pool:
        picks = rng.integers(0, len(draw_pool), size=n_draws)
        for i, k in enumerate(picks):
            idx, mean, cov = draw_pool[k]
            try:
                Lc = np.linalg.cholesky(cov + 1e-14 * np.eye(idx.size))
                xi_draws[i, idx] = mean + Lc @ rng.standard_normal(idx.size)
            except np.linalg.LinAlgError:
                xi_draws[i, idx] = mean

    incl = z_samples.reshape(-1, P).mean(axis=0)
    info = {
        "sigma2": sigma2,
        "tau_0": tau_0,
        "map_z": best_z,
        "map_logp": best_lp,
        "incl_prob": incl,
    }
    return z_samples, xi_draws, info


def vi_map(Phi: np.ndarray, y: np.ndarray, pi_0: float = 0.1,
           tau_0: float | None = None, n_draws: int = 200, seed: int = 0):
    """Mean-field variational fast path (WFS-VI runtime variant).

    Returns the same (z_samples, xi_draws, info) interface as
    collapsed_gibbs so it can be swapped into the pipeline."""
    rng = np.random.default_rng(seed)
    K, P = Phi.shape
    sigma2 = estimate_sigma2(Phi, y)
    if tau_0 is None:
        tau_0 = max(1.0, float(np.linalg.norm(y)))
    G = Phi.T @ Phi / sigma2 + np.eye(P) / tau_0 ** 2
    rhs = Phi.T @ y / sigma2
    xi_mean = np.linalg.solve(G, rhs)
    var = np.maximum(np.diag(np.linalg.inv(G)), 1e-300)
    bf = -0.5 * np.log(tau_0 ** 2) + 0.5 * np.log(var) \
        + 0.5 * xi_mean ** 2 / var
    log_odds = np.clip(bf + np.log(pi_0 / (1 - pi_0)), -40, 40)
    q_z = 1.0 / (1.0 + np.exp(-log_odds))
    z_map = q_z > 0.5
    # pseudo-samples so bic_refine sees a candidate union
    z_samples = np.tile(q_z > 0.2, (1, 8, 1))
    xi_draws = xi_mean[None, :] + \
        np.sqrt(var)[None, :] * rng.standard_normal((n_draws, P))
    xi_draws *= (rng.random((n_draws, P)) < q_z[None, :])
    info = {"sigma2": sigma2, "tau_0": tau_0, "map_z": z_map,
            "map_logp": np.nan, "incl_prob": q_z}
    return z_samples, xi_draws, info
