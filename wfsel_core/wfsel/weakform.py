"""Weak-form (Galerkin) design construction.

Test functions are the compactly supported polynomial bumps
    psi(t) = (1 - z^2)^p,   z = (t - c) / tau,  |z| < 1,
with p >= 3 so that psi'' is continuous up to the support boundary
(required for the k = 2 integration by parts on second-order targets).

All integrals use uniform-grid trapezoidal quadrature.  Because every
psi is supported strictly inside (t_0, T), boundary terms vanish and
the trapezoid weights reduce to dt.

The function `weak_design` also returns the *noise-structure matrix*
S (K x N): the target-side noise of row k is  sum_n S[k, n] eps_n, so
the projected-noise covariance is  sigma^2 S S^T  in closed form.
This is the basis of the GLS whitening analysis: the
pseudo-likelihood's independence approximation
is replaced by the exact overlap covariance of the test functions.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.signal import savgol_filter

from .library import Feature


def bump_windows(t: np.ndarray, tau: float, p: int = 4,
                 spacing_frac: float = 0.4):
    """psi, psi', psi'' for all centers of one scale, on the full grid.

    Returns (Psi, dPsi, ddPsi) each of shape (K_scale, N).
    """
    t0, t1 = t[0], t[-1]
    if 2 * tau >= (t1 - t0):
        tau = 0.45 * (t1 - t0)
    step = max(spacing_frac * tau, (t[1] - t[0]))
    centers = np.arange(t0 + tau, t1 - tau + 1e-12, step)
    if centers.size == 0:
        centers = np.array([0.5 * (t0 + t1)])
    Z = (t[None, :] - centers[:, None]) / tau
    inside = np.abs(Z) < 1.0
    om = np.where(inside, 1.0 - Z ** 2, 0.0)
    Psi = om ** p
    dPsi = np.where(inside, -2 * p * Z * om ** (p - 1), 0.0) / tau
    ddPsi = np.where(
        inside,
        -2 * p * om ** (p - 1) + 4 * p * (p - 1) * Z ** 2 * om ** (p - 2),
        0.0,
    ) / tau ** 2
    return Psi, dPsi, ddPsi


def weak_design(
    feats: List[Feature],
    t: np.ndarray,
    X: np.ndarray,
    target_channel: int,
    target_order: int,
    tau_list: List[float],
    p: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-scale weak-form regression system.

    Returns
    -------
    A : (K, P) design;  b : (K,) target;  S : (K, N) noise structure of b;
    scale_id : (K,) index of the scale each row belongs to.
    """
    dt = t[1] - t[0]
    N = t.size
    A_blocks, b_blocks, S_blocks, sid = [], [], [], []
    xT = X[:, target_channel]

    for ell, tau in enumerate(tau_list):
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=p)
        if target_order == 1:
            b = -(dPsi @ xT) * dt
            S = -dPsi * dt
        elif target_order == 2:
            b = (ddPsi @ xT) * dt
            S = ddPsi * dt
        else:
            raise ValueError("target_order must be 1 or 2")

        cols = []
        for ft in feats:
            if ft.kind == "state":
                cols.append((Psi @ ft.f(X)) * dt)
            elif ft.kind == "forcing":
                cols.append((Psi @ ft.f(t)) * dt)
            elif ft.kind == "deriv":
                # int g(x) x' psi = -int G(x) psi'   (k = 1 class)
                cols.append(-(dPsi @ ft.G(X)) * dt)
            elif ft.kind == "totdev":
                # int (d^k/dt^k G) psi = (-1)^k int G psi^(k)
                if ft.order == 2:
                    cols.append((ddPsi @ ft.G(X)) * dt)
                elif ft.order == 1:
                    cols.append(-(dPsi @ ft.G(X)) * dt)
                else:
                    raise ValueError("totdev order must be 1 or 2")
        A = np.stack(cols, axis=1)

        # variance-stabilising per-scale normalisation (kept for the
        # non-GLS ablation path; harmless under GLS whitening)
        nrm = 1.0 / np.sqrt(tau)
        A_blocks.append(A * nrm)
        b_blocks.append(b * nrm)
        S_blocks.append(S * nrm)
        sid.extend([ell] * A.shape[0])

    return (np.vstack(A_blocks), np.concatenate(b_blocks),
            np.vstack(S_blocks), np.array(sid))


def default_tau_list(T: float, L: int = 3,
                     scale: float = 1.0) -> List[float]:
    fracs = {1: [0.05], 2: [0.03, 0.09], 3: [0.02, 0.05, 0.10]}[L]
    return [f * scale * T for f in fracs]


def gls_whiten(A: np.ndarray, b: np.ndarray, S: np.ndarray,
               ridge: float = 1e-8):
    """Whiten rows by the closed-form projected-noise covariance
    C = S S^T (up to sigma^2, which the likelihood estimates).

    Returns (A_w, b_w, L) with L the Cholesky factor used.
    """
    from scipy.linalg import solve_triangular

    K = A.shape[0]
    C = S @ S.T
    tr = np.trace(C) / K
    C = C + ridge * max(tr, 1e-300) * np.eye(K)
    L = np.linalg.cholesky(C)
    A_w = solve_triangular(L, A, lower=True)
    b_w = solve_triangular(L, b, lower=True)
    return A_w, b_w, L


def estimate_derivative(x: np.ndarray, dt: float, sigma_rel: float,
                        order: int = 1) -> np.ndarray:
    """Savitzky-Golay smoothed derivative for the strong-form baselines.

    Window grows with the noise level (standard SINDy practice)."""
    N = x.size
    if sigma_rel >= 5e-2:
        w = int(0.04 * N)
    elif sigma_rel >= 1e-2:
        w = int(0.025 * N)
    elif sigma_rel >= 1e-3:
        w = int(0.01 * N)
    else:
        w = 7
    w = max(7, w | 1)  # odd, >= 7
    return savgol_filter(x, window_length=min(w, N - (1 - N % 2)),
                         polyorder=3, deriv=order, delta=dt)


def smooth_states(X: np.ndarray, dt: float, sigma_rel: float) -> np.ndarray:
    """Matching Savitzky-Golay smoothing of the states themselves."""
    if sigma_rel <= 0:
        return X.copy()
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        N = X.shape[0]
        if sigma_rel >= 5e-2:
            w = int(0.04 * N)
        elif sigma_rel >= 1e-2:
            w = int(0.025 * N)
        else:
            w = int(0.01 * N)
        w = max(7, w | 1)
        out[:, j] = savgol_filter(X[:, j], window_length=min(w, N - (1 - N % 2)),
                                  polyorder=3)
    return out
