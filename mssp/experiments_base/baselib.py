"""Shared code for the base experiments.

Adds to the core code base (imported unchanged from ../../wfsel_core):
  * the complete first-order errors-in-variables (EIV) covariance of the
    weak-form residual, with channel-specific noise, cross-column terms and the
    target-design correlation;
  * a difference-based estimate of each channel's noise level;
  * OLS intervals on a given support under any row covariance;
  * a temporal sample split (selection rows and inference rows use disjoint
    samples), replacing the random row split;
  * a copy of the deployed fit that also returns the posterior draws, so that
    coverage can be evaluated at any nominal level.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

import _paths  # noqa: F401
from wfsel.bayes import collapsed_gibbs, vi_map
from wfsel.library import build_library
from wfsel.model import (DEFAULTS, _column_normalize, _t_backward,
                          _practical_filter, _ols_intervals)
from wfsel.refine import bic_refine, bootstrap_stability, _ols
from wfsel.systems import SYSTEMS_BY_NAME, simulate, add_noise
from wfsel.weakform import bump_windows, default_tau_list, weak_design
from wfsel.eiv import design_noise_blocks

H_FD = 1e-5


# ------------------------------------------------------------------ data
def make_data(name, sigma, seed):
    sysd = SYSTEMS_BY_NAME[name]
    d = simulate(sysd, seed=seed)
    X = add_noise(d["X"], sigma, seed=seed)
    return sysd, d["t"], X, d["X"]


def library(sysd, d_obs):
    spec = dict(sysd.lib)
    spec["omega"] = sysd.omega
    spec["target_order"] = 2 if sysd.second_order else 1
    return build_library(spec, d_obs)


def deployed_design(sysd, t, X, e, sigma_rel, opts=None):
    """Exactly the design of model.wfs_ode: multiscale weak form plus the
    validated O(sigma^2) design debiasing (target-channel noise level)."""
    opts = {**DEFAULTS, **(opts or {})}
    feats = library(sysd, X.shape[1])
    tau_list = default_tau_list(sysd.T, L=opts["L"], scale=opts["tau_scale"])
    order = 2 if sysd.second_order else 1
    A, b, S, _ = weak_design(feats, t, X, target_channel=e,
                             target_order=order, tau_list=tau_list, p=opts["p"])
    A_raw = A.copy()
    pack = None
    sig_abs = float(sigma_rel * X[:, e].std()) if sigma_rel > 0 else 0.0
    if sig_abs > 0:
        Bias, Fac = design_noise_blocks(feats, t, X, tau_list, sig_abs,
                                        p=opts["p"])
        cn = np.linalg.norm(A, axis=0)
        bn = np.linalg.norm(Bias, axis=0)
        ok = bn <= opts.get("eiv_tol", 0.05) * np.maximum(cn, 1e-300)
        A = A - Bias * ok[None, :]
        cs = np.linalg.norm(A, axis=0)
        cs[cs < 1e-300] = 1.0
        pack = ([F / c for F, c in zip(Fac, cs)], sig_abs)
    return dict(A=A, b=b, S=S, feats=feats, names=[f.name for f in feats],
                tau_list=tau_list, order=order, pack=pack, sig_abs=sig_abs,
                A_raw=A_raw, p=opts["p"])


def channel_bias(feats, t, X, tau_list, sigmas, p=4):
    """First-order column mean shift 1/2 sum_c sigma_c^2 W_k d^2 g / dx_c^2 with a
    separate noise level per channel (rows scaled as weak_design)."""
    dt = t[1] - t[0]
    blocks = []
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=p)
        nrm = 1.0 / np.sqrt(tau)
        cols = []
        for ft in feats:
            W = _test_weights(ft, Psi, dPsi, ddPsi)
            if W is None:
                cols.append(np.zeros(Psi.shape[0]))
                continue
            _, d2 = _partials(ft, X)
            g2 = sum(0.5 * s_ ** 2 * d for s_, d in zip(sigmas, d2))
            cols.append((W @ g2) * dt * nrm)
        blocks.append(np.stack(cols, axis=1))
    return np.vstack(blocks)


def inference_design(design, t, X, sigmas, tol=0.05):
    """Design for inference: the raw weak design minus the channel-specific mean
    shift for the given noise levels, where it is at most `tol` of the column norm
    (the same rule as the selection design)."""
    A0 = design["A_raw"]
    Bc = channel_bias(design["feats"], t, X, design["tau_list"], sigmas, p=design["p"])
    ok = np.linalg.norm(Bc, axis=0) <= tol * np.maximum(np.linalg.norm(A0, axis=0), 1e-300)
    return A0 - Bc * ok[None, :]


# ------------------------------------------------------------------ noise level
def sigma_hat(y):
    """Noise standard deviation from fourth differences (robust MAD form).
    For a smooth signal sampled finely, Delta^4 y is dominated by noise and
    Var(Delta^4 eps) = 70 sigma^2."""
    d4 = np.diff(y, n=4)
    return float(1.4826 * np.median(np.abs(d4 - np.median(d4))) / np.sqrt(70.0))


# ------------------------------------------------------------------ rows
def row_windows(t, tau_list, p=4):
    """(center, tau) of every row, in the order weak_design stacks them."""
    out = []
    t0, t1 = t[0], t[-1]
    for tau in tau_list:
        tt = tau if 2 * tau < (t1 - t0) else 0.45 * (t1 - t0)
        step = max(0.4 * tt, t[1] - t[0])
        centers = np.arange(t0 + tt, t1 - tt + 1e-12, step)
        if centers.size == 0:
            centers = np.array([0.5 * (t0 + t1)])
        out += [(c, tt) for c in centers]
    return np.array(out)


def temporal_halves(t, tau_list):
    """Rows whose window lies wholly in the first or wholly in the second half
    of the record. Rows crossing the midpoint are dropped, so the two halves
    use disjoint samples."""
    w = row_windows(t, tau_list)
    tm = 0.5 * (t[0] + t[-1])
    first = np.where(w[:, 0] + w[:, 1] <= tm)[0]
    second = np.where(w[:, 0] - w[:, 1] >= tm)[0]
    return first, second


# ------------------------------------------------------------------ EIV
def _partials(ft, X):
    """First and pure second partial derivatives of a feature's state function,
    one array per observed channel (central differences)."""
    if ft.kind == "forcing":
        z = np.zeros(X.shape[0])
        return [z] * X.shape[1], [z] * X.shape[1]

    def val(Z):
        return ft.G(Z) if ft.kind in ("deriv", "totdev") else ft.f(Z)
    v0 = val(X)
    d1, d2 = [], []
    for c in range(X.shape[1]):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, c] += H_FD
        Xm[:, c] -= H_FD
        vp, vm = val(Xp), val(Xm)
        d1.append((vp - vm) / (2 * H_FD))
        d2.append((vp - 2 * v0 + vm) / (H_FD * H_FD))
    return d1, d2


def _test_weights(ft, Psi, dPsi, ddPsi):
    if ft.kind == "state":
        return Psi
    if ft.kind == "deriv":
        return -dPsi
    if ft.kind == "totdev":
        return ddPsi if ft.order == 2 else -dPsi
    return None  # forcing: noise-free column


def full_residual_cov(design, t, X, e, xi, sigmas, support, rows=None,
                      weights=None):
    """Complete first-order covariance of the weak-form residual b - A xi,

        C_R = sum_c sigma_c^2 R_c R_c^T,
        R_c = delta_{c,e} B - sum_{j in S} xi_j D_{j,c},

    with B the target weights and D_{j,c} = W_{k_j} diag(d g_j / d x_c) the
    design weights of column j for channel c (rows scaled as in weak_design).
    `weights` replaces the constant step dt by per-sample quadrature weights
    (non-uniform timestamps)."""
    feats, tau_list, order = design["feats"], design["tau_list"], design["order"]
    dt = t[1] - t[0]
    wq = np.full(t.size, dt) if weights is None else np.asarray(weights)
    idx = np.where(support)[0]
    parts = {j: _partials(feats[j], X)[0] for j in idx}
    blocks = []
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
        nrm = 1.0 / np.sqrt(tau)
        Bt = (-dPsi if order == 1 else ddPsi) * wq[None, :] * nrm
        Rc = []
        for c in range(X.shape[1]):
            R = Bt.copy() if c == e else np.zeros_like(Bt)
            for j in idx:
                W = _test_weights(feats[j], Psi, dPsi, ddPsi)
                if W is None:
                    continue
                R -= xi[j] * (W * (parts[j][c] * wq)[None, :]) * nrm
            Rc.append(R)
        blocks.append(Rc)
    Rc_all = [np.vstack([blocks[l][c] for l in range(len(tau_list))])
              for c in range(X.shape[1])]
    if rows is not None:
        Rc_all = [R[rows] for R in Rc_all]
    return sum(s * s * (R @ R.T) for s, R in zip(sigmas, Rc_all))


def ols_cov(A, b, support, C=None):
    """OLS on a support; covariance from the row covariance C (sandwich), or the
    naive iid form when C is None. Returns (xi, se) in original units."""
    idx = np.where(support)[0]
    P = A.shape[1]
    xi, se = np.zeros(P), np.full(P, np.nan)
    if idx.size == 0:
        return xi, se
    As = A[:, idx]
    beta = _ols(As, b)
    xi[idx] = beta
    Qi = np.linalg.pinv(As.T @ As)
    if C is None:
        r = b - As @ beta
        s2 = float(r @ r) / max(As.shape[0] - idx.size, 1)
        cov = s2 * Qi
    else:
        cov = Qi @ As.T @ C @ As @ Qi
    se[idx] = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return xi, se


# ------------------------------------------------------------------ deployed fit
def fit_deployed(A_raw, b, seed, opts=None, eiv_pack=None, rows=None):
    """model.fit_equation (no GLS), returning also the posterior draws and the
    MAP support. `rows` restricts the regression to a subset of rows."""
    opts = {**DEFAULTS, **(opts or {})}
    if rows is not None:
        A_raw, b = A_raw[rows], b[rows]
    A = A_raw.copy()
    An, scale = _column_normalize(A)
    P = An.shape[1]
    if opts["use_vi"]:
        z_samples, xi_draws, info = vi_map(An, b, pi_0=opts["pi_0"])
    else:
        z_samples, xi_draws, info = collapsed_gibbs(
            An, b, pi_0=opts["pi_0"], n_iter=opts["n_iter"],
            n_chains=opts["n_chains"], seed=seed)
    map_S = info["map_z"].copy()
    S_hat = bic_refine(z_samples, An, b, gamma=opts["ebic_gamma"])[0] \
        if opts["ebic_refine"] else map_S.copy()
    if opts["bootstrap"] and S_hat.any():
        from wfsel.bayes_gpu import gpu_available, bootstrap_stability_gpu
        freq = None
        if opts.get("use_gpu", True) and gpu_available():
            try:
                freq = bootstrap_stability_gpu(An, b, n_boot=opts["n_boot"],
                                               pi_0=opts["pi_0"],
                                               gamma=opts["ebic_gamma"],
                                               seed=seed + 1)
            except Exception:
                freq = None
        if freq is None:
            freq = bootstrap_stability(An, b, n_boot=opts["n_boot"],
                                       pi_0=opts["pi_0"],
                                       gamma=opts["ebic_gamma"], seed=seed + 1)
        S_hat = S_hat & (freq >= opts["boot_thresh"])
    if S_hat.any():
        S_hat = _t_backward(An, b, S_hat, t_min=opts.get("t_min", 2.5))
    if S_hat.any():
        S_hat = _practical_filter(An, b, S_hat, rel_tol=opts.get("rel_tol", 1e-4))
    xi = np.zeros(P)
    if S_hat.any():
        xi[S_hat] = _ols(An[:, S_hat], b)
    return dict(support=S_hat, coef=xi / scale, map_support=map_S,
                incl_prob=info.get("incl_prob", np.zeros(P)),
                draws=xi_draws / scale[None, :] if xi_draws.shape[0]
                else np.zeros((0, P)), z_samples=z_samples, info=info)


def eiv_diag_se(A, b, support, xi_full, pack):
    """The per-column EIV interval of the pilot pipeline:
    residual variance plus sum_j xi_j^2 V_j V_j^T, no cross terms."""
    from wfsel.model import _eiv_intervals
    An, scale = _column_normalize(A)
    lo, hi = _eiv_intervals(An, b, support, 0.10, pack[0], pack[1], scale)
    return (hi - lo) / (2 * norm.ppf(0.95)) / scale


def nominal_z(level):
    return norm.ppf(0.5 + level / 2)


# ------------------------------------------------------------------ corrected LS
def _design_noise_factors(design, t, X, e, support, weights=None):
    """Per-channel first-order noise factors of the target (B_c) and of each
    selected column (D_{j,c}), stacked over scales, rows scaled as weak_design."""
    feats, tau_list, order = design["feats"], design["tau_list"], design["order"]
    dt = t[1] - t[0]
    wq = np.full(t.size, dt) if weights is None else np.asarray(weights)
    idx = np.where(support)[0]
    parts = {j: _partials(feats[j], X)[0] for j in idx}
    nc = X.shape[1]
    Bc = [[] for _ in range(nc)]
    Dc = {j: [[] for _ in range(nc)] for j in idx}
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
        nrm = 1.0 / np.sqrt(tau)
        Bt = (-dPsi if order == 1 else ddPsi) * wq[None, :] * nrm
        for c in range(nc):
            Bc[c].append(Bt if c == e else np.zeros_like(Bt))
            for j in idx:
                W = _test_weights(feats[j], Psi, dPsi, ddPsi)
                Dc[j][c].append(np.zeros_like(Bt) if W is None else
                                (W * (parts[j][c] * wq)[None, :]) * nrm)
    Bc = [np.vstack(b) for b in Bc]
    Dc = {j: [np.vstack(d) for d in Dc[j]] for j in idx}
    return idx, Bc, Dc


def corrected_ls(design, t, X, e, A, b, support, sigmas, rows=None,
                 weights=None):
    """Errors-in-variables corrected least squares on a fixed support.

    OLS solves A_S^T (b - A_S xi) = 0, but with a noisy design
    E[A_S^T (b - A_S xi*)] = sum_c sigma_c^2 tr(D_{j,c}^T R_c(xi*)) != 0, which
    biases xi_hat by O(sigma^2). Because R_c is linear in xi, removing this
    expectation gives the linear estimating equation
        (A^T A - sum_c sigma_c^2 T_c) xi = A^T b - sigma_e^2 t_e,
    T_c[j,k] = tr(D_{j,c}^T D_{k,c}),  t_e[j] = tr(D_{j,e}^T B_e)
    (Fuller's corrected least squares). The covariance is the sandwich with the
    complete residual covariance C_R. Returns (xi, se) in original units."""
    P = A.shape[1]
    xi, se = np.zeros(P), np.full(P, np.nan)
    idx, Bc, Dc = _design_noise_factors(design, t, X, e, support, weights)
    if idx.size == 0:
        return xi, se
    if rows is not None:
        Bc = [Bm[rows] for Bm in Bc]
        Dc = {j: [Dm[rows] for Dm in Dc[j]] for j in idx}
        A, b = A[rows], b[rows]
    As = A[:, idx]
    k = idx.size
    Tm = np.zeros((k, k))
    tv = np.zeros(k)
    for c, s in enumerate(sigmas):
        s2 = s * s
        for a, ja in enumerate(idx):
            tv[a] += s2 * float(np.sum(Dc[ja][c] * Bc[c]))
            for bb, jb in enumerate(idx):
                Tm[a, bb] += s2 * float(np.sum(Dc[ja][c] * Dc[jb][c]))
    Qt = As.T @ As - Tm
    beta = np.linalg.solve(Qt, As.T @ b - tv)
    xi[idx] = beta
    # complete residual covariance at the corrected estimate
    C = np.zeros((As.shape[0], As.shape[0]))
    for c, s in enumerate(sigmas):
        R = Bc[c].copy()
        for a, j in enumerate(idx):
            R -= beta[a] * Dc[j][c]
        C += s * s * (R @ R.T)
    Qi = np.linalg.inv(Qt)
    cov = Qi @ As.T @ C @ As @ Qi
    se[idx] = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return xi, se


def corrected_ls_multi(design, t, X, e, A, b, support, sigma_sets, rows=None,
                       weights=None, with_phi=False):
    """corrected_ls for several noise-level vectors, building the noise factors
    once. `A` is one design or a list of designs aligned with `sigma_sets` (each
    debiased for its own noise levels). Returns a list of (xi, se), or of
    (xi, se, phi) with `with_phi`, where phi = ||b - A_S xi||^2 / tr(M C_R M^T),
    M = I - A_S Q^-1 A_S^T, is the dispersion (lack-of-fit) ratio."""
    A_list = A if isinstance(A, (list, tuple)) else [A] * len(sigma_sets)
    P = A_list[0].shape[1]
    idx, Bc, Dc = _design_noise_factors(design, t, X, e, support, weights)
    out = []
    if idx.size == 0:
        return [((np.zeros(P), np.full(P, np.nan), np.nan) if with_phi else
                 (np.zeros(P), np.full(P, np.nan))) for _ in sigma_sets]
    if rows is not None:
        Bc = [Bm[rows] for Bm in Bc]
        Dc = {j: [Dm[rows] for Dm in Dc[j]] for j in idx}
        A_list = [Am[rows] for Am in A_list]
        b = b[rows]
    k = idx.size
    nc = len(Bc)
    TT = np.zeros((nc, k, k))
    tt = np.zeros((nc, k))
    for c in range(nc):
        for a, ja in enumerate(idx):
            tt[c, a] = float(np.sum(Dc[ja][c] * Bc[c]))
            for bb in range(a, k):
                v = float(np.sum(Dc[ja][c] * Dc[idx[bb]][c]))
                TT[c, a, bb] = TT[c, bb, a] = v
    for Am, sigmas in zip(A_list, sigma_sets):
        As = Am[:, idx]
        G = As.T @ As
        s2 = np.array(sigmas) ** 2
        Qt = G - np.tensordot(s2, TT, axes=1)
        xi, se = np.zeros(P), np.full(P, np.nan)
        try:
            beta = np.linalg.solve(Qt, As.T @ b - s2 @ tt)
        except np.linalg.LinAlgError:
            out.append((xi, se, np.nan) if with_phi else (xi, se))
            continue
        xi[idx] = beta
        C = np.zeros((As.shape[0], As.shape[0]))
        for c in range(nc):
            R = Bc[c].copy()
            for a, j in enumerate(idx):
                R -= beta[a] * Dc[j][c]
            C += s2[c] * (R @ R.T)
        Qi = np.linalg.inv(Qt)
        cov = Qi @ As.T @ C @ As @ Qi
        se[idx] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        if with_phi:
            Mm = np.eye(As.shape[0]) - As @ Qi @ As.T
            res = b - As @ beta
            ex = float(np.trace(Mm @ C @ Mm.T))
            out.append((xi, se, float(res @ res) / ex if ex > 0 else np.nan))
        else:
            out.append((xi, se))
    return out


# ------------------------------------------------------------------ MSTLS / WENDy
class CovEngine:
    """Fast WENDy covariance C(w) = sum_c sigma_c^2 R_c(w) R_c(w)^T for one design.
    Every weak-form row is a combination of the three test-function matrices
    Psi, Psi', Psi''; R_c is therefore assembled from three aggregated weight
    vectors per scale, so the cost does not grow with the support size."""

    TYPE = {"state": (0, 1.0), "deriv": (1, -1.0)}

    def __init__(self, design, t, X, e, sigmas):
        self.des, self.t, self.X, self.e = design, t, X, e
        self.sig2 = np.array(sigmas, dtype=float) ** 2
        self.dt = t[1] - t[0]
        self.win = []
        for tau in design["tau_list"]:
            Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
            self.win.append(((Psi, dPsi, ddPsi), 1.0 / np.sqrt(tau)))
        self.tgt = (1, -1.0) if design["order"] == 1 else (2, 1.0)
        self.parts = {}

    def _type(self, ft):
        if ft.kind == "state":
            return (0, 1.0)
        if ft.kind == "deriv":
            return (1, -1.0)
        if ft.kind == "totdev":
            return (2, 1.0) if ft.order == 2 else (1, -1.0)
        return None

    def _p(self, j):
        if j not in self.parts:
            self.parts[j] = _partials(self.des["feats"][j], self.X)[0]
        return self.parts[j]

    def R(self, w, support, c):
        N = self.t.size
        v = np.zeros((3, N))
        if c == self.e:
            v[self.tgt[0]] += self.tgt[1]
        for j in np.where(support)[0]:
            if w[j] == 0:
                continue
            ty = self._type(self.des["feats"][j])
            if ty is None:
                continue
            v[ty[0]] -= w[j] * ty[1] * self._p(j)[c]
        v *= self.dt
        blocks = []
        for mats, nrm in self.win:
            Rb = np.zeros_like(mats[0])
            for k in range(3):
                if np.any(v[k]):
                    Rb += mats[k] * v[k][None, :]
            blocks.append(Rb * nrm)
        return np.vstack(blocks)

    def C(self, w, support):
        M = sum(m[0][0].shape[0] for m in self.win)
        C = np.zeros((M, M))
        for c in range(self.X.shape[1]):
            if self.sig2[c] > 0:
                Rc = self.R(w, support, c)
                C += self.sig2[c] * (Rc @ Rc.T)
        return C


def wendy_fit(A, b, support, eng, max_its=5, tol=1e-4, reg=1e-4):
    """WENDy iteratively reweighted GLS on a fixed support (Bortz et al. 2023):
    w_{k+1} = argmin (b - A w)^T C(w_k)^{-1} (b - A w), started from OLS."""
    P = A.shape[1]
    idx = np.where(support)[0]
    w = np.zeros(P)
    if idx.size == 0:
        return w
    As = A[:, idx]
    w[idx] = _ols(As, b)
    if eng is None or not np.any(eng.sig2 > 0):
        return w
    for _ in range(max_its):
        C = eng.C(w, support)
        # (1 - r) C + r I with I scaled to C's mean diagonal (MSTLS-WENDy uses r = 1e-4)
        C = (1 - reg) * C + reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
        try:
            Lc = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            break
        Aw = np.linalg.solve(Lc, As)
        bw = np.linalg.solve(Lc, b)
        new = _ols(Aw, bw)
        done = np.linalg.norm(new - w[idx]) <= tol * max(np.linalg.norm(w[idx]), 1e-300)
        w[idx] = new
        if done:
            break
    return w


def mstls(A, b, fit=None, lambdas=None):
    """Modified STLS of WSINDy (Messenger & Bortz 2021): nonuniform thresholds
    I_j = [lam*max(1, |b|/|G_j|), lam^-1*min(1, |b|/|G_j|)], threshold chosen on
    log10(lam) in linspace(-4, 0, 50) by the loss
    L(lam) = |G(w_lam - w_0)| / |G w_0| + |w_lam|_0 / J.
    `fit(support)` returns the coefficient vector on a support (OLS by default,
    WENDy for MSTLS-WENDy); fits are memoized by support."""
    P = A.shape[1]
    lambdas = 10.0 ** np.linspace(-4, 0, 50) if lambdas is None else lambdas
    memo = {}

    def F(S):
        key = tuple(np.where(S)[0])
        if key not in memo:
            if fit is None:
                w = np.zeros(P)
                if S.any():
                    w[S] = _ols(A[:, S], b)
            else:
                w = fit(S)
            memo[key] = w
        return memo[key]

    bn = np.linalg.norm(b)
    gn = np.maximum(np.linalg.norm(A, axis=0), 1e-300)
    ratio = bn / gn
    full = np.ones(P, dtype=bool)
    w0 = F(full)
    Gw0 = np.linalg.norm(A @ w0) + 1e-300
    best, best_loss = w0, np.inf
    for lam in lambdas:
        lo = lam * np.maximum(1.0, ratio)
        hi = (1.0 / lam) * np.minimum(1.0, ratio)
        S = full.copy()
        w = w0
        for _ in range(P):
            keep = S & (np.abs(w) >= lo) & (np.abs(w) <= hi)
            if keep.sum() == S.sum():
                break
            S = keep
            w = F(S)
        loss = np.linalg.norm(A @ (w - w0)) / Gw0 + S.sum() / P
        if loss < best_loss - 1e-15:
            best_loss, best = loss, w
    return best
