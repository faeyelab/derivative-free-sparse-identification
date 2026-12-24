"""Errors-in-variables correction for the weak-form design.

Motivation
----------
The projected *target* noise has a closed-form covariance, and whitening
by it is the natural repair for the row-independence pseudo-likelihood.
Empirically that repair fails: whitening degrades both
selection and calibration.  The diagnosis is that noise also enters the
*design* through the nonlinear features, and that this term dominates.

This module models that term instead of ignoring it.

Delta method
------------
With observations y_n = x_n + eps_n, eps ~ N(0, sigma^2), a library
feature obeys

    phi_j(y) = phi_j(x) + phi_j'(x) eps + 1/2 phi_j''(x) eps^2 + ...

so the weak-form column  A_kj = dt * sum_n Psi_kn phi_j(y_n)  carries

    bias      E[A_kj] - A_kj^true  =  (sigma^2/2) dt sum_n Psi_kn phi_j''(x_n)
    covariance Cov(A_kj, A_lj)     =  sigma^2 dt^2 sum_n Psi_kn Psi_ln
                                      phi_j'(x_n)^2                     (*)

Both are computable from the observed data (using y in place of x, which
is correct to the order retained).  Equation (*) is the design-side
analogue of the target-side covariance S S^T and is what the GLS
whitening omits.

What we do with it
------------------
1. `feature_bias_correction` removes the O(sigma^2) mean shift from the
   design, which is a genuine debiasing of the normal equations.
2. `eiv_interval_inflation` returns, for a selected support S, the
   additional coefficient covariance induced by design-side noise,

       Cov_extra(xi_S) ~= (A_S^T A_S)^{-1} ( sum_j xi_j^2 C_j )
                          (A_S^T A_S)^{-1},

   with C_j the (K x K) matrix in (*).  This is a first-order
   error-propagation term: the design uncertainty acts like extra noise
   with magnitude proportional to the coefficients themselves, which is
   why it is invisible to any target-side-only treatment.

The intervals produced by adding this term are what the paper reports as
the EIV-corrected construction.
"""

from __future__ import annotations

import numpy as np

from .library import Feature


def _feature_derivs(ft: Feature, X: np.ndarray, h: float = 1e-5):
    """(phi', phi'') of a feature w.r.t. the observed channel(s).

    Central differences in the state are exact enough here: the features
    are analytic and h is chosen well above float noise."""
    if ft.kind == "forcing":
        z = np.zeros(X.shape[0])
        return z, z

    def val(Z):
        if ft.kind in ("deriv", "totdev"):
            return ft.G(Z)
        return ft.f(Z)

    d1 = np.zeros(X.shape[0])
    d2 = np.zeros(X.shape[0])
    for c in range(X.shape[1]):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, c] += h
        Xm[:, c] -= h
        vp, vm, v0 = val(Xp), val(Xm), val(X)
        d1 += (vp - vm) / (2 * h)
        d2 += (vp - 2 * v0 + vm) / (h * h)
    return d1, d2


def design_noise_blocks(feats, t, X, tau_list, sigma_abs, p=4):
    """Per-feature design-noise covariance factors.

    Returns (Bias, Fac) where Bias is (K, P) -- the O(sigma^2) mean shift
    of the design -- and Fac is a list of P arrays of shape (K, N), the
    per-feature weights W_j with C_j = sigma^2 W_j W_j^T."""
    from .weakform import bump_windows

    dt = t[1] - t[0]
    Bias_blocks, Fac_blocks = [], []
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=p)
        nrm = 1.0 / np.sqrt(tau)
        bias_cols, fac_cols = [], []
        for ft in feats:
            d1, d2 = _feature_derivs(ft, X)
            if ft.kind == "state":
                W, Wb = Psi, Psi
            elif ft.kind == "forcing":
                W, Wb = np.zeros_like(Psi), np.zeros_like(Psi)
            elif ft.kind == "deriv":
                W, Wb = -dPsi, -dPsi
            elif ft.kind == "totdev":
                W, Wb = (ddPsi, ddPsi) if ft.order == 2 else (-dPsi, -dPsi)
            else:
                raise ValueError(ft.kind)
            bias_cols.append(0.5 * sigma_abs ** 2 * (Wb @ d2) * dt * nrm)
            fac_cols.append((W * d1[None, :]) * dt * nrm)
        Bias_blocks.append(np.stack(bias_cols, axis=1))
        Fac_blocks.append(fac_cols)
    Bias = np.vstack(Bias_blocks)
    P = len(feats)
    Fac = [np.vstack([Fac_blocks[l][j] for l in range(len(tau_list))])
           for j in range(P)]
    return Bias, Fac


def feature_bias_correction(A, Bias):
    """Remove the O(sigma^2) delta-method mean shift from the design."""
    return A - Bias


def eiv_interval_inflation(A, S, xi, Fac, sigma_abs):
    """Extra coefficient covariance from design-side noise on support S.

    Returns a (|S|, |S|) matrix to be ADDED to the usual OLS covariance
    before forming intervals."""
    idx = np.where(S)[0]
    if idx.size == 0:
        return np.zeros((0, 0))
    As = A[:, idx]
    G = As.T @ As
    try:
        Ginv = np.linalg.inv(G + 1e-12 * np.trace(G) / max(idx.size, 1)
                             * np.eye(idx.size))
    except np.linalg.LinAlgError:
        return np.zeros((idx.size, idx.size))
    # M = sum_j xi_j^2 C_j , with C_j = sigma^2 W_j W_j^T
    M = np.zeros((As.shape[0], As.shape[0]))
    for j in idx:
        w = xi[j]
        if abs(w) < 1e-300:
            continue
        Wj = Fac[j]
        M += (w * w) * (Wj @ Wj.T)
    M *= sigma_abs ** 2
    return Ginv @ (As.T @ M @ As) @ Ginv
