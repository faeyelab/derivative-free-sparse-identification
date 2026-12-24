"""Certified selection: exact minimization of a calibrated criterion over a
conditioning-constrained search space, and the quantities of Theorem 2.

Calibrated criterion (Theorem 2 with nu = nu_lib, constant per-term penalty rho):
    J_cal(S) = RSS(S) / (2 nu_hat) + rho |S|,   S in S(k, kappa0),
where nu_hat is the restricted noise variance lambda_max(Q' C_hat Q) of the weak-form
residual covariance C_hat (WENDy's first-order covariance at a pilot fit, estimated
noise levels) on the span Q of the library, and
    rho = rho_req(P, k, delta) = max_a  phi_a / (2 a),
    phi_a = a + 2 sqrt(a u_a) + 2 u_a,  u_a = a (1 + log P) + log(4 / delta),
is the smallest penalty for which the superset condition (C1) holds with the Gaussian
term alone. RSS uses ordinary least squares."""
from __future__ import annotations

import numpy as np

from bnb import bnb, default_order, lam_min


def rho_required(P, k, delta=0.1, s=1):
    vals = []
    for a in range(1, max(k - s, 1) + 1):
        u = a * (1.0 + np.log(P)) + np.log(4.0 / delta)
        phi = a + 2.0 * np.sqrt(a * u) + 2.0 * u
        vals.append(phi / (2.0 * a))
    return float(max(vals))


class L0Objective:
    """J(S) = RSS(S)/(2 nu) + rho |S| with an exact OLS residual; same interface as
    bnb.Objective (quad non-increasing, penalty non-decreasing)."""

    def __init__(self, A, y, nu, rho):
        self.G = A.T @ A
        self.xty = A.T @ y
        self.yty = float(y @ y)
        self.nu = float(nu)
        self.rho = float(rho)
        self.P = A.shape[1]

    def rss(self, idx):
        if len(idx) == 0:
            return self.yty
        idx = np.asarray(idx)
        Gs = self.G[np.ix_(idx, idx)]
        xs = self.xty[idx]
        try:
            w = np.linalg.solve(Gs, xs)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(Gs, xs, rcond=None)[0]
        return max(self.yty - float(xs @ w), 0.0)

    def J(self, idx):
        return self.rss(idx) / (2 * self.nu) + self.rho * len(idx)

    def lb(self, F, U):
        return self.rss(list(F) + list(U)) / (2 * self.nu) + self.rho * len(F)


def restricted_variance(C, A):
    """lambda_max of C restricted to span(A) (A with full column span)."""
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    U = U[:, s > 1e-10 * s[0]]
    return float(np.linalg.eigvalsh(U.T @ C @ U)[-1])


def certified_select(An, b, nu_hat, k=10, kappa0=1e-3, delta=0.1, m=5,
                     incumbents=(), max_nodes=1_000_000, time_limit=300.0):
    P = An.shape[1]
    rho = rho_required(P, k, delta)
    obj = L0Objective(An, b, nu_hat, rho)
    # order: kappa0-feasible greedy is implicit; use |t| order of a ridge fit
    order = default_order(An, b)
    res = bnb(obj, k=k, kappa0=kappa0, m=m, order=order, incumbents=incumbents,
              max_nodes=max_nodes, time_limit=time_limit)
    res["rho"] = rho
    res["obj"] = obj
    return res
