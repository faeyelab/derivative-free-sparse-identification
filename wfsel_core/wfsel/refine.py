"""EBIC-refined support search, bootstrap stability, OLS debiasing.

Ported from the WFS family codebase (identical logic); the bootstrap
re-runs a short collapsed-Gibbs + EBIC refinement on row resamples.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _ols(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    if Phi.shape[1] == 0:
        return np.zeros(0)
    return np.linalg.lstsq(Phi, y, rcond=None)[0]


def ebic(Phi: np.ndarray, y: np.ndarray, S: np.ndarray,
         gamma: float = 1.0) -> float:
    """Extended BIC (Chen & Chen 2008)."""
    K, P = Phi.shape
    Phi_S = Phi[:, S]
    if Phi_S.shape[1] == 0:
        rss = float(y @ y)
    else:
        beta = _ols(Phi_S, y)
        r = y - Phi_S @ beta
        rss = float(r @ r)
    rss = max(rss, 1e-300)
    s = int(np.sum(S))
    return K * np.log(rss / max(K, 1)) + s * np.log(K) \
        + 2 * gamma * np.log(max(1, P)) * s


def bic_refine(z_samples: np.ndarray, Phi: np.ndarray, y: np.ndarray,
               min_freq: float = 0.1, gamma: float = 1.0
               ) -> Tuple[np.ndarray, np.ndarray]:
    """EBIC-best subset within the union of frequently visited supports:
    greedy backward elimination then greedy forward addition."""
    C, T, P = z_samples.shape
    freq = z_samples.reshape(-1, P).mean(axis=0)
    candidates = np.where(freq >= min_freq)[0]
    if candidates.size == 0:
        return np.zeros(P, dtype=bool), np.zeros(P)

    S = np.zeros(P, dtype=bool)
    S[candidates] = True
    best = ebic(Phi, y, S, gamma=gamma)
    improved = True
    while improved and S.any():
        improved = False
        for j in np.where(S)[0]:
            S_try = S.copy()
            S_try[j] = False
            v = ebic(Phi, y, S_try, gamma=gamma)
            if v < best:
                best, S, improved = v, S_try, True
                break
    improved = True
    while improved:
        improved = False
        for j in candidates:
            if S[j]:
                continue
            S_try = S.copy()
            S_try[j] = True
            v = ebic(Phi, y, S_try, gamma=gamma)
            if v < best:
                best, S, improved = v, S_try, True
                break

    xi = np.zeros(P)
    if S.any():
        xi[S] = _ols(Phi[:, S], y)
    return S, xi


def bootstrap_stability(Phi: np.ndarray, y: np.ndarray, n_boot: int = 30,
                        pi_0: float = 0.1, tau_0: float | None = None,
                        min_freq: float = 0.1, gamma: float = 1.0,
                        seed: int = 0) -> np.ndarray:
    """Row-bootstrap inclusion frequency of the Gibbs+EBIC support."""
    from .bayes import collapsed_gibbs

    rng = np.random.default_rng(seed)
    K, P = Phi.shape
    incl = np.zeros(P)
    for b in range(n_boot):
        idx = rng.integers(0, K, size=K)
        Phi_b, y_b = Phi[idx], y[idx]
        z_samples, _, _ = collapsed_gibbs(
            Phi_b, y_b, pi_0=pi_0, tau_0=tau_0, n_iter=80, n_chains=1,
            seed=int(rng.integers(2 ** 31)), n_draws=0,
        )
        S, _ = bic_refine(z_samples, Phi_b, y_b, min_freq=min_freq,
                          gamma=gamma)
        incl += S
    return incl / n_boot
