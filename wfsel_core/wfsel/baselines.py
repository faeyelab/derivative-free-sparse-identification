"""External baselines and the variants demanded in the reviews.

Every baseline returns the same per-equation dict interface as
model.wfs_ode: {names, support, coef, runtime}.

Library policies
----------------
'poly'  : state-only polynomial library (the library of the standard pysindy baselines).
'full'  : IDENTICAL library to WFS — polynomials + trig-in-x +
          forcing + linear-in-derivative columns where representable
          (library-parity protocol).  Strong-form methods obtain the
          derivative columns from Savitzky-Golay estimates; the weak
          form obtains them derivative-free via the antiderivative
          identity.

Post-processing parity
----------------------
'*_parity' variants additionally receive WFS's model-selection
post-processing (EBIC over the support path + OLS debiasing), which
is a dominant ingredient (library-parity ablation).
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from .library import build_library, strong_design
from .refine import ebic, _ols
from .weakform import (default_tau_list, estimate_derivative,
                       smooth_states, weak_design)


# ---------------------------------------------------------------------------
# Core sparse solvers
# ---------------------------------------------------------------------------

def _lam_grid(A, b, n=14):
    """Scale-adaptive threshold grid.

    The design is assumed column-normalised (see `_normalize`), which is
    essential for high-degree libraries: a degree-5 polynomial library on
    Lorenz spans ~7 orders of magnitude in column norm, and any grid
    anchored to raw coefficients degenerates.  The grid is a geometric
    sweep of fractions of the largest pilot (SVD least-squares)
    coefficient, so one protocol serves every system."""
    pilot = np.linalg.lstsq(A, b, rcond=1e-10)[0]
    scale = float(np.max(np.abs(pilot)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return scale * np.logspace(-3, -0.05, n)


def _ebic_sel(A, b, xi, gamma=0.5):
    """EBIC with a mild high-dimensional penalty: plain BIC is too weak
    to sparsify when K is in the thousands."""
    K, P = A.shape
    r = b - A @ xi
    rss = max(float(r @ r), 1e-300)
    s = np.count_nonzero(xi)
    return K * np.log(rss / K) + s * np.log(K) + 2 * gamma * s * np.log(P)


def stlsq_bic(A: np.ndarray, b: np.ndarray, n_iter: int = 10) -> np.ndarray:
    """STLSQ with the threshold selected by EBIC over a scale-adaptive
    grid.  Every thresholding baseline receives this same tuning
    protocol so that no method is penalised by an arbitrary threshold."""
    best, best_v = np.zeros(A.shape[1]), np.inf
    for lam in _lam_grid(A, b):
        xi = stlsq(A, b, lam=lam, n_iter=n_iter)
        v = _ebic_sel(A, b, xi)
        if v < best_v:
            best_v, best = v, xi
    return best


def sr3_bic(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    best, best_v = np.zeros(A.shape[1]), np.inf
    for lam in _lam_grid(A, b):
        xi = sr3(A, b, lam=lam)
        v = _ebic_sel(A, b, xi)
        if v < best_v:
            best_v, best = v, xi
    return best


def stlsq(A: np.ndarray, b: np.ndarray, lam: float = 0.1,
          n_iter: int = 10) -> np.ndarray:
    """Sequential thresholded least squares on a column-normalised
    design with unit-variance target (pysindy's STLSQ)."""
    P = A.shape[1]
    keep = np.ones(P, dtype=bool)
    xi = np.zeros(P)
    for _ in range(n_iter):
        if not keep.any():
            break
        xi_k = _ols(A[:, keep], b)
        xi = np.zeros(P)
        xi[keep] = xi_k
        new_keep = np.abs(xi) >= lam
        if (new_keep == keep).all():
            break
        keep = new_keep
    return xi


def lasso_cd(A: np.ndarray, b: np.ndarray, lam: float,
             n_iter: int = 400, tol: float = 1e-8) -> np.ndarray:
    """Cyclic coordinate-descent LASSO (columns need not be unit norm)."""
    K, P = A.shape
    xi = np.zeros(P)
    col_sq = (A ** 2).sum(axis=0)
    r = b.copy()
    for _ in range(n_iter):
        max_d = 0.0
        for j in range(P):
            if col_sq[j] < 1e-300:
                continue
            rho = A[:, j] @ r + col_sq[j] * xi[j]
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / col_sq[j]
            d = new - xi[j]
            if d != 0.0:
                r -= A[:, j] * d
                xi[j] = new
                max_d = max(max_d, abs(d))
        if max_d < tol:
            break
    return xi


def lasso_bic(A: np.ndarray, b: np.ndarray, n_lam: int = 20) -> np.ndarray:
    """LASSO path with BIC selection of lambda (coefficients NOT debiased
    -- the plain-LASSO baseline)."""
    lam_max = np.max(np.abs(A.T @ b))
    lams = lam_max * np.logspace(-4, -0.05, n_lam)
    best, best_bic = np.zeros(A.shape[1]), np.inf
    K = A.shape[0]
    for lam in lams:
        xi = lasso_cd(A, b, lam)
        S = np.abs(xi) > 1e-10
        r = b - A @ xi
        rss = max(float(r @ r), 1e-300)
        bic = K * np.log(rss / K) + S.sum() * np.log(K)
        if bic < best_bic:
            best_bic, best = bic, xi
    return best


def sr3(A: np.ndarray, b: np.ndarray, lam: float = 0.1, nu: float = 1.0,
        n_iter: int = 100) -> np.ndarray:
    """SR3 relaxed sparse regression with hard-threshold prox."""
    K, P = A.shape
    H = A.T @ A + np.eye(P) / nu
    Aty = A.T @ b
    w = np.zeros(P)
    for _ in range(n_iter):
        xi = np.linalg.solve(H, Aty + w / nu)
        w_new = np.where(np.abs(xi) >= lam, xi, 0.0)
        if np.allclose(w_new, w, atol=1e-10):
            w = w_new
            break
        w = w_new
    S = np.abs(w) > 0
    out = np.zeros(P)
    if S.any():
        out[S] = _ols(A[:, S], b)
    return out


def ebic_path_refine(A: np.ndarray, b: np.ndarray,
                     gamma: float = 1.0) -> np.ndarray:
    """WFS's post-processing given ANY design: build a candidate
    path by magnitude-ranked OLS deletion + STLSQ/LASSO supports, pick
    the EBIC-best subset, OLS-debias.  Used for the '*_parity' runs."""
    P = A.shape[1]
    cands = set()
    for lam in (0.02, 0.05, 0.1, 0.2, 0.4):
        cands.add(tuple(np.where(np.abs(stlsq(A, b, lam=lam)) > 0)[0]))
    xi_l = lasso_bic(A, b)
    order = np.argsort(-np.abs(xi_l))
    for s in range(0, min(P, 8) + 1):
        cands.add(tuple(sorted(order[:s])))
    best_S, best_v = np.zeros(P, dtype=bool), np.inf
    for c in cands:
        S = np.zeros(P, dtype=bool)
        S[list(c)] = True
        v = ebic(A, b, S, gamma=gamma)
        if v < best_v:
            best_v, best_S = v, S
    # same practical-significance filter the deployed pipeline uses,
    # so the parity comparison is like-for-like
    if best_S.any():
        from .model import _practical_filter
        best_S = _practical_filter(A, b, best_S)
    xi = np.zeros(P)
    if best_S.any():
        xi[best_S] = _ols(A[:, best_S], b)
    return xi


# ---------------------------------------------------------------------------
# Design construction shared by the baselines
# ---------------------------------------------------------------------------

def _lib_spec(sys, policy: str) -> dict:
    """Three graded library policies.

    'poly'  : state-only polynomial library, the standard pysindy protocol.
    'state' : WFS's full *state* library (polynomials, trig, exp,
              forcing) but WITHOUT the linear-in-derivative regressors.
              This is the fair main comparison: it removes the library
              advantage that is not part of the claimed contribution,
              while preserving the structural fact that SINDy-family
              methods have no x' regressor.
    'full'  : identical library to WFS, including x'."""
    order = 2 if sys.second_order else 1
    if policy == "poly":
        return dict(poly_deg=sys.lib.get("poly_deg", 3), trig_x=False,
                    exp_negx=False, forcing=False, deriv=False,
                    totdev2=False, omega=sys.omega, target_order=order)
    if policy == "state":
        return dict(sys.lib, deriv=False, totdev2=False, omega=sys.omega,
                    target_order=order)
    return dict(sys.lib, omega=sys.omega, target_order=order)


def _strong_system(t, X, sys, sigma_rel, e, spec):
    """Pointwise design + Savitzky-Golay target for equation e."""
    dt = t[1] - t[0]
    Xs = smooth_states(X, dt, sigma_rel)
    feats = build_library(spec, X.shape[1])
    names = [f.name for f in feats]
    order = 2 if sys.second_order else 1
    target = estimate_derivative(X[:, e], dt, sigma_rel, order=order)
    Xdot = Xddot = None
    if spec.get("deriv", False) or spec.get("totdev2", False):
        Xdot = estimate_derivative(X[:, 0], dt, sigma_rel, order=1)[:, None]
    if spec.get("totdev2", False):
        Xddot = estimate_derivative(X[:, 0], dt, sigma_rel, order=2)[:, None]
    A = strong_design(feats, t, Xs, Xdot_est=Xdot, Xddot_est=Xddot)
    # trim Savitzky-Golay edge artefacts
    m = max(5, int(0.02 * t.size))
    return A[m:-m], target[m:-m], names


def _weak_system(t, X, sys, e, spec, L=1):
    feats = build_library(spec, X.shape[1])
    names = [f.name for f in feats]
    order = 2 if sys.second_order else 1
    if L == 1:
        tau_list = [default_tau_list(sys.T, L=3)[1]]  # the middle scale
    else:
        tau_list = default_tau_list(sys.T, L=L)
    A, b, S, _ = weak_design(feats, t, X, target_channel=e,
                             target_order=order, tau_list=tau_list)
    return A, b, names


def _normalize(A, b, raw=False):
    """Return (A', b', unscale) with coef_original = coef' / unscale.

    raw=True leaves the system untouched (pysindy-style thresholding on
    raw coefficients); raw=False unit-normalises columns and the target
    (used by the LASSO path, which needs comparable column scales)."""
    if raw:
        return A, b, np.ones(A.shape[1])
    cs = np.linalg.norm(A, axis=0)
    cs[cs < 1e-300] = 1.0
    bs = np.std(b) + 1e-300
    return A / cs, b / bs, cs / bs


def _package(names, xi_norm, unscale, t0):
    coef = xi_norm / unscale * 1.0
    return dict(names=names, support=np.abs(coef) > 1e-10, coef=coef,
                runtime=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Public baseline runners: (t, X, sys, sigma_rel, seed) -> list of dicts
# ---------------------------------------------------------------------------

def _run_solver(t, X, sys, sigma_rel, seed, *, form: str, policy: str,
                solver: str, L: int = 1):
    n_eq = 1 if sys.second_order else X.shape[1]
    out = []
    spec = _lib_spec(sys, policy)
    for e in range(n_eq):
        t0 = time.perf_counter()
        if form == "strong":
            A, b, names = _strong_system(t, X, sys, sigma_rel, e, spec)
        else:
            A, b, names = _weak_system(t, X, sys, e, spec, L=L)
        An, bn, unscale = _normalize(A, b)
        if solver == "stlsq":
            xi = stlsq_bic(An, bn)
        elif solver == "lasso":
            xi = lasso_bic(An, bn)
        elif solver == "sr3":
            xi = sr3_bic(An, bn)
        elif solver == "esindy":
            rng = np.random.default_rng(seed)
            K = An.shape[0]
            votes = np.zeros(An.shape[1])
            coefs = []
            for _ in range(30):
                idx = rng.integers(0, K, size=K)
                xb = stlsq_bic(An[idx], bn[idx])
                votes += np.abs(xb) > 0
                coefs.append(xb)
            keep = votes / 30 >= 0.6
            med = np.median(np.stack(coefs), axis=0)
            xi = np.where(keep, med, 0.0)
            S = np.abs(xi) > 0
            if S.any():
                xi = np.zeros(An.shape[1])
                xi[S] = _ols(An[:, S], bn)
        elif solver == "parity":
            xi = ebic_path_refine(An, bn)
        else:
            raise ValueError(solver)
        out.append(_package(names, xi, unscale, t0))
    return out


def make_baselines() -> Dict[str, callable]:
    """Method registry.  Keys are the method names used in results."""
    B = {}
    # -- the 7 external/ablation baselines of the main table -----------
    B["SINDy"] = lambda *a: _run_solver(*a, form="strong", policy="state",
                                        solver="stlsq")
    B["SINDy-PI"] = sindy_pi
    B["ARGOS"] = argos
    B["NODE+d"] = node_distill
    B["E-SINDy"] = lambda *a: _run_solver(*a, form="strong", policy="state",
                                          solver="esindy")
    B["SR3"] = lambda *a: _run_solver(*a, form="strong", policy="state",
                                      solver="sr3")
    B["WeakSINDy"] = lambda *a: _run_solver(*a, form="weak", policy="state",
                                            solver="stlsq", L=1)
    # library-parity re-runs
    B["SINDy-par"] = lambda *a: _run_solver(*a, form="strong", policy="full",
                                            solver="parity")
    B["WeakSINDy-par"] = lambda *a: _run_solver(*a, form="weak",
                                                policy="full",
                                                solver="parity", L=1)
    # derivative-augmented baselines
    B["LASSO+deriv"] = lambda *a: _run_solver(*a, form="strong",
                                              policy="full", solver="lasso")
    B["WeakSINDy+deriv"] = lambda *a: _run_solver(*a, form="weak",
                                                  policy="full",
                                                  solver="stlsq", L=1)
    # poly-only protocol variants, for the graded library table
    B["SINDy-poly"] = lambda *a: _run_solver(*a, form="strong",
                                             policy="poly", solver="stlsq")
    B["WeakSINDy-poly"] = lambda *a: _run_solver(*a, form="weak",
                                                 policy="poly",
                                                 solver="stlsq", L=1)
    return B


# ---------------------------------------------------------------------------
# Additional external baselines
# ---------------------------------------------------------------------------

def sindy_pi(t, X, sys, sigma_rel, seed):
    """SINDy-PI (Kaheman et al., 2020): parallel implicit identification.

    For each candidate 'pivot' column j the implicit relation
    Theta_{-j} xi = theta_j is solved by STLSQ; the pivot achieving the
    smallest normalised residual defines the recovered equation.  We run
    the pivot search over the target derivative plus every library
    column, as in the reference implementation.
    """
    spec = _lib_spec(sys, "state")
    n_eq = 1 if sys.second_order else X.shape[1]
    out = []
    for e in range(n_eq):
        t0 = time.perf_counter()
        A, b, names = _strong_system(t, X, sys, sigma_rel, e, spec)
        An, bn, unscale = _normalize(A, b)
        best_xi, best_res = np.zeros(A.shape[1]), np.inf
        # pivot 0: the derivative itself (explicit form)
        for lam in _lam_grid(An, bn):
            xi = stlsq(An, bn, lam=lam)
            r = bn - An @ xi
            res = float(r @ r) / max(float(bn @ bn), 1e-300) \
                + 1e-3 * np.count_nonzero(xi)
            if res < best_res:
                best_res, best_xi = res, xi
        # implicit pivots: regress each library column on the rest + b
        P = An.shape[1]
        for j in range(P):
            keep = [k for k in range(P) if k != j]
            Aj = np.column_stack([An[:, keep], bn])
            tj = An[:, j]
            if np.linalg.norm(tj) < 1e-12:
                continue
            xj = stlsq_bic(Aj, tj)
            cb = xj[-1]
            if abs(cb) < 1e-6:
                continue
            # rearrange  theta_j = sum_k c_k theta_k + c_b * b  =>  b = ...
            xi = np.zeros(P)
            xi[j] = 1.0 / cb
            for idx, k in enumerate(keep):
                xi[k] = -xj[idx] / cb
            r = bn - An @ xi
            res = float(r @ r) / max(float(bn @ bn), 1e-300) \
                + 1e-3 * np.count_nonzero(xi)
            if res < best_res:
                best_res, best_xi = res, xi
        out.append(_package(names, best_xi, unscale, t0))
    return out


def argos(t, X, sys, sigma_rel, seed):
    """ARGOS (Egan et al., 2024): bootstrapped adaptive-LASSO with
    statistical thresholding on Savitzky-Golay-smoothed derivatives.

    NumPy reimplementation (without goal-oriented sampling-rate tuning):
    an adaptive-LASSO path selected by BIC, then B bootstrap refits;
    terms whose bootstrap 95% CI covers zero are dropped, and the
    survivors are OLS-debiased.
    """
    spec = _lib_spec(sys, "state")
    n_eq = 1 if sys.second_order else X.shape[1]
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n_eq):
        t0 = time.perf_counter()
        A, b, names = _strong_system(t, X, sys, sigma_rel, e, spec)
        An, bn, unscale = _normalize(A, b)
        # adaptive weights from a ridge pilot
        P = An.shape[1]
        pilot = np.linalg.solve(An.T @ An + 1e-3 * np.eye(P), An.T @ bn)
        w = 1.0 / np.maximum(np.abs(pilot), 1e-6)
        Aw = An / w[None, :]
        xi_w = lasso_bic(Aw, bn)
        xi0 = xi_w / w
        S = np.abs(xi0) > 1e-10
        if S.any():
            K = An.shape[0]
            boots = []
            for _ in range(40):
                idx = rng.integers(0, K, size=K)
                try:
                    boots.append(_ols(An[idx][:, S], bn[idx]))
                except np.linalg.LinAlgError:
                    pass
            if boots:
                Bm = np.stack(boots)
                lo = np.quantile(Bm, 0.025, axis=0)
                hi = np.quantile(Bm, 0.975, axis=0)
                keep = (lo > 0) | (hi < 0)          # CI excludes zero
                idx_S = np.where(S)[0]
                S = np.zeros(P, dtype=bool)
                S[idx_S[keep]] = True
        xi = np.zeros(P)
        if S.any():
            xi[S] = _ols(An[:, S], bn)
        out.append(_package(names, xi, unscale, t0))
    return out


def node_distill(t, X, sys, sigma_rel, seed):
    """Neural-ODE + symbolic distillation (NODE+d).

    An MLP surrogate is fitted to the smoothed derivative field, then
    distilled by STLSQ on a state-space grid sampled from the observed
    trajectory support (torch, GPU when available)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spec = _lib_spec(sys, "state")
    n_eq = 1 if sys.second_order else X.shape[1]
    dt = t[1] - t[0]
    Xs = smooth_states(X, dt, sigma_rel)
    out = []
    for e in range(n_eq):
        t0 = time.perf_counter()
        order = 2 if sys.second_order else 1
        target = estimate_derivative(X[:, e], dt, sigma_rel, order=order)
        m = max(5, int(0.02 * t.size))
        Xtr = torch.tensor(Xs[m:-m], dtype=torch.float32, device=dev)
        ytr = torch.tensor(target[m:-m], dtype=torch.float32,
                           device=dev).unsqueeze(1)
        mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-8
        ymu, ysd = ytr.mean(), ytr.std() + 1e-8
        g = torch.Generator(device=dev).manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(Xtr.shape[1], 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Zi, Yi = (Xtr - mu) / sd, (ytr - ymu) / ysd
        for _ in range(500):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(Zi), Yi)
            loss.backward()
            opt.step()
        # distillation grid over the observed state support
        lo, hi = Xtr.min(0).values, Xtr.max(0).values
        G = lo + (hi - lo) * torch.rand((3000, Xtr.shape[1]),
                                        generator=g, device=dev)
        with torch.no_grad():
            yg = (net((G - mu) / sd) * ysd + ymu).squeeze(1).cpu().numpy()
        Gn = G.cpu().numpy()
        feats = build_library(spec, Gn.shape[1])
        names = [f.name for f in feats]
        Ag = strong_design(feats, np.zeros(Gn.shape[0]), Gn)
        An, bn, unscale = _normalize(Ag, yg)
        xi = stlsq_bic(An, bn)
        out.append(_package(names, xi, unscale, t0))
    return out
