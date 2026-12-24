"""Candidate library with canonical term naming.

Library classes
---------------
state  : f(x) evaluated pointwise on the observed state (polynomials,
         trig-in-x).
forcing: known functions of time (sin t, cos t).
deriv  : TOTAL-DERIVATIVE atoms  T = d^k/dt^k G(x).  For any smooth G
         and any k,
              int (d^k/dt^k G(x)) psi dt = (-1)^k int G(x) psi^(k) dt,
         so the weak-form column is exactly derivative-free.  This is
         the maximal derivative-free class (paper, Theorem 1).

         k = 1 gives the familiar linear-in-derivative terms
              d/dt G(x) = G'(x) x'                       (= g(x) x'),
         but k = 2 gives atoms that are NONLINEAR in x',
              d2/dt2 G(x) = G''(x) x'^2 + G'(x) x'',
         which are exactly what conservation-law-form dynamics
              d/dt[ m(x) x' ] = F(x)
         (configuration-dependent inertia / variable mass) require.
         Such systems are unreachable by state-only libraries and by
         pointwise methods without differentiating the data twice.

Variable names are x, y, z for state dimensions 1..3.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Callable, List, Optional

import numpy as np

VAR_NAMES = ["x", "y", "z"]


@dataclass
class Feature:
    name: str
    kind: str                  # 'state' | 'forcing' | 'deriv' | 'totdev'
    f: Callable                # state: f(X)->(N,);  forcing: f(t)->(N,)
    G: Optional[Callable] = None   # deriv/totdev: the inner G(x)->(N,)
    order: int = 1                 # totdev: k in  d^k/dt^k G(x)


def _poly_name(exps) -> str:
    parts = []
    for v, e in zip(VAR_NAMES, exps):
        if e == 1:
            parts.append(v)
        elif e >= 2:
            parts.append(f"{v}^{e}")
    return " ".join(parts) if parts else "1"


def _poly_features(dim: int, deg: int) -> List[Feature]:
    feats = []
    for d in range(deg + 1):
        for combo in combinations_with_replacement(range(dim), d):
            exps = [combo.count(i) for i in range(dim)] + [0] * (3 - dim)
            name = _poly_name(exps)

            def f(X, exps=tuple(exps[:dim])):
                out = np.ones(X.shape[0])
                for i, e in enumerate(exps):
                    if e:
                        out = out * X[:, i] ** e
                return out

            feats.append(Feature(name, "state", f))
    return feats


def build_library(spec: dict, dim: int) -> List[Feature]:
    """Build the library for one system.

    spec keys: poly_deg (int), trig_x (bool), forcing (bool), deriv (bool).
    `dim` is the number of *observed* state channels (1 for second-order
    systems where only x is observed).
    """
    feats = _poly_features(dim, spec.get("poly_deg", 3))

    if spec.get("trig_x", False):
        feats.append(Feature("sin(x)", "state", lambda X: np.sin(X[:, 0])))
        feats.append(Feature("cos(x)", "state", lambda X: np.cos(X[:, 0])))

    if spec.get("exp_negx", False):
        feats.append(Feature("exp(-x)", "state",
                             lambda X: np.exp(-np.clip(X[:, 0], -20, 20))))

    if spec.get("forcing", False):
        om = spec.get("omega", 1.0)
        feats.append(Feature("sin(wt)", "forcing",
                             lambda t, om=om: np.sin(om * t)))
        feats.append(Feature("cos(wt)", "forcing",
                             lambda t, om=om: np.cos(om * t)))

    # Derivative regressors are admissible only for second-order
    # targets: for a first-order system, x' IS the regression target of
    # equation 0, and including it yields the degenerate fit x' = x'.
    if spec.get("deriv", False) and spec.get("target_order", 2) >= 2:
        # k = 1 linear-in-derivative regressors with closed-form
        # antiderivatives.  The benchmark deploys g = 1 for both groups that
        # use derivative regressors; the extra g are available but off
        # by default.
        feats.append(Feature("x'", "deriv",
                             lambda X: np.ones(X.shape[0]),
                             G=lambda X: X[:, 0]))
        if spec.get("deriv_poly", False):
            feats.append(Feature("x x'", "deriv",
                                 lambda X: X[:, 0],
                                 G=lambda X: 0.5 * X[:, 0] ** 2))
            feats.append(Feature("x^2 x'", "deriv",
                                 lambda X: X[:, 0] ** 2,
                                 G=lambda X: X[:, 0] ** 3 / 3.0))

    # ---- second-order total-derivative atoms  d2/dt2 G(x) -------------
    # These are nonlinear in x' and are the atoms required by
    # conservation-law-form dynamics d/dt[m(x) x'] = F(x).
    if spec.get("totdev2", False):
        # G = x^{p+1}/(p+1)  =>  d2/dt2 G = x^p x'' + p x^{p-1} x'^2,
        # i.e. exactly d/dt[ x^p x' ].
        for p in spec.get("totdev2_powers", (1, 2)):
            def _G(X, p=p):
                return X[:, 0] ** (p + 1) / (p + 1.0)
            nm = ("D2[x^2/2]" if p == 1 else f"D2[x^{p+1}/{p+1}]")
            feats.append(Feature(nm, "totdev", _G, G=_G, order=2))
    return feats


def _dG(ft: Feature, X: np.ndarray, h: float = 1e-5):
    """(G', G'') of a feature's inner function, by central differences."""
    Xp, Xm = X.copy(), X.copy()
    Xp[:, 0] += h
    Xm[:, 0] -= h
    vp, v0, vm = ft.G(Xp), ft.G(X), ft.G(Xm)
    return (vp - vm) / (2 * h), (vp - 2 * v0 + vm) / (h * h)


def strong_design(feats: List[Feature], t: np.ndarray, X: np.ndarray,
                  Xdot_est: Optional[np.ndarray] = None,
                  Xddot_est: Optional[np.ndarray] = None) -> np.ndarray:
    """Pointwise (strong-form) design matrix.

    Strong-form methods CAN represent the total-derivative atoms of
    Theorem 1, but only by differentiating the data: the order-k atom
    d^k/dt^k G(x) expands to a polynomial in the estimated derivatives,

        k = 1:  G'(x) x'
        k = 2:  G''(x) x'^2 + G'(x) x''.

    Building the column this way is the fair comparison -- it isolates
    the cost of pointwise differentiation rather than withholding the
    atom from the baseline."""
    cols = []
    for ft in feats:
        if ft.kind == "state":
            cols.append(ft.f(X))
        elif ft.kind == "forcing":
            cols.append(ft.f(t))
        elif ft.kind == "deriv":
            if Xdot_est is None:
                raise ValueError("deriv features need Xdot_est")
            cols.append(ft.f(X) * Xdot_est[:, 0])
        elif ft.kind == "totdev":
            if Xdot_est is None:
                raise ValueError("totdev features need Xdot_est")
            g1, g2 = _dG(ft, X)
            if ft.order == 1:
                cols.append(g1 * Xdot_est[:, 0])
            else:
                if Xddot_est is None:
                    raise ValueError("order-2 totdev needs Xddot_est")
                cols.append(g2 * Xdot_est[:, 0] ** 2
                            + g1 * Xddot_est[:, 0])
    return np.stack(cols, axis=1)
