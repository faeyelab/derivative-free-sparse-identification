"""Silverbox benchmark (Wigren and Schoukens, ECC 2013): an electronic circuit that implements a
Duffing oscillator, measured output y (V2, a position-like signal) and input u (V1), sampled at
610.35 Hz. Real measurements, a system with an input, one degree of freedom (flat by Theorem 1).

Split (as in the nonlinear_benchmarks package): multisine part = samples 40650:127400, first 75%
for training (train_val), last 25% test; arrow part = samples 100:40575 ("full", which leaves the
training amplitude range near its end) and its first 32000 samples ("no extrapolation").
Error: RMSE in mV of free-run simulation from the measured input, first 50 samples excluded.

Weak design. Bump test functions (1 - z^2)^4 with half-widths of m samples, centers every
0.4 m samples, rectangle quadrature (the record is uniformly sampled), built as sparse
matrices so that 65000-sample records fit in memory. The half-width set is chosen on a
validation split (last 20% of train_val) by the simulation error, separately for every
method (the Savitzky-Golay window for SINDy), then each model is refitted on all of train_val.

Library (class D with input): D2[y] target; D1[y], D1[y^2/2], D1[y^3/3]; 1, y, y^2, y^3, y^4,
y^5; u, D1[u]. Selectors: CWS (k = 8, kappa0 = 1e-3, rho = 2 rho_req, nu from the restricted
noise variance floored by the pilot residual variance), pilot (Gibbs best visited + pruning),
weak-form MSTLS (WSINDy), strong-form STLSQ on Savitzky-Golay derivatives (SINDy), least squares
on all terms, linear second-order model (D1[y], 1, y, u).
Output: results_core/silverbox.json"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.io import loadmat
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
import _paths  # noqa: F401,E402
from baselib import fit_deployed, sigma_hat, mstls  # noqa: E402
from wfsel.model import _column_normalize, _t_backward, _practical_filter  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.baselines import stlsq_bic, _normalize  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective, rho_required  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data_ext", "silverbox", "SilverboxFiles", "SNLS80mV.mat")
OUT = os.path.join(ROOT, "results_core", "silverbox.json")
FS = 610.35
DT = 1.0 / FS
OPTS = {"ebic_refine": False, "bootstrap": False}
WIDTHS = [(4, 8, 12), (6, 10, 16), (8, 12, 20), (12, 20, 32)]
INIT = 50

# (name, order, G(y,u), dG/dy)
LIB = [
    ("D1[y]", 1, lambda y, u: y, lambda y, u: np.ones_like(y)),
    ("D1[y^2/2]", 1, lambda y, u: 0.5 * y ** 2, lambda y, u: y),
    ("D1[y^3/3]", 1, lambda y, u: y ** 3 / 3, lambda y, u: y ** 2),
    ("1", 0, lambda y, u: np.ones_like(y), lambda y, u: np.zeros_like(y)),
    ("y", 0, lambda y, u: y, lambda y, u: np.ones_like(y)),
    ("y^2", 0, lambda y, u: y ** 2, lambda y, u: 2 * y),
    ("y^3", 0, lambda y, u: y ** 3, lambda y, u: 3 * y ** 2),
    ("y^4", 0, lambda y, u: y ** 4, lambda y, u: 4 * y ** 3),
    ("y^5", 0, lambda y, u: y ** 5, lambda y, u: 5 * y ** 4),
    ("u", 0, lambda y, u: u, lambda y, u: np.zeros_like(y)),
    ("D1[u]", 1, lambda y, u: u, lambda y, u: np.zeros_like(y)),
]
NAMES = [a[0] for a in LIB]
LINEAR = ["D1[y]", "1", "y", "u"]


def load():
    o = loadmat(DATA)
    u, y = o["V1"][0].astype(float), o["V2"][0].astype(float)
    ms = np.arange(40650, 127400)
    s = int(len(ms) * 0.75)
    return dict(u=u, y=y, train=ms[:s], test_ms=ms[s:], arrow=np.arange(100, 40575),
                arrow_noex=np.arange(100, 100 + 32000))


def windows(N, m):
    """Sparse W_k (k = 0, 1, 2) with the signs of mech_systems.design: columns of D_t^k G are
    W_k @ G, W_0 = psi, W_1 = -psi', W_2 = psi'', scaled by dt / sqrt(tau)."""
    tau = m * DT
    z = np.arange(-m, m + 1) / m
    om = 1.0 - z ** 2
    p = 4
    k0 = om ** p
    k1 = -2 * p * z * om ** (p - 1) / tau
    k2 = (-2 * p * om ** (p - 1) + 4 * p * (p - 1) * z ** 2 * om ** (p - 2)) / tau ** 2
    step = max(int(round(0.4 * m)), 1)
    centers = np.arange(m, N - m, step)
    rows = np.repeat(np.arange(centers.size), 2 * m + 1)
    cols = (centers[:, None] + np.arange(-m, m + 1)[None, :]).ravel()
    nrm = DT / np.sqrt(tau)
    mk = lambda kv: sp.csr_matrix((np.tile(kv, centers.size) * nrm, (rows, cols)),
                                  shape=(centers.size, N))
    return {0: mk(k0), 1: mk(-k1), 2: mk(k2)}


def weak_design(y, u, widths):
    Ws = [windows(y.size, m) for m in widths]
    A = np.vstack([np.stack([W[k] @ G(y, u) for _, k, G, _ in LIB], 1) for W in Ws])
    b = np.concatenate([W[2] @ y for W in Ws])
    return A, b, Ws


def noise_part(Ws, y, u, xi, sigma, An):
    """lambda_max of the first-order covariance of b - A xi restricted to span(An),
    computed as sigma^2 ||R^T U||^2 with R sparse (noise on y only)."""
    blocks = []
    for W in Ws:
        R = W[2].copy()
        for (nm, k, G, dG), x in zip(LIB, xi):
            if x != 0:
                R = R - x * (W[k] @ sp.diags(dG(y, u)))
        blocks.append(R)
    R = sp.vstack(blocks).tocsr()
    U, s, _ = np.linalg.svd(An, full_matrices=False)
    U = U[:, s > 1e-10 * s[0]]
    RU = R.T @ U
    return float(sigma ** 2 * np.linalg.eigvalsh(RU.T @ RU)[-1])


def cws(A, b, Ws, y, u, seed=0):
    r = fit_deployed(A, b, seed, OPTS)
    pilot = r["support"] if r["support"].any() else r["map_support"]
    An, sc = _column_normalize(A)
    P = An.shape[1]
    xi = np.zeros(P)
    if pilot.any():
        xi[pilot] = _ols(An[:, pilot], b) / sc[pilot]
    sig = sigma_hat(y)
    nu_noise = noise_part(Ws, y, u, xi, sig, An)
    rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
    nu_res = float(rp @ rp) / max(len(b) - int(pilot.sum()), 1)
    nu = max(nu_noise, nu_res)
    obj = L0Objective(An, b, nu, 2.0 * rho_required(P, 8, 0.1))
    rb = bnb(obj, k=8, kappa0=1e-3, m=3, order=default_order(An, b),
             incumbents=[list(np.where(pilot)[0])], time_limit=300)
    S = np.zeros(P, bool)
    S[rb["top"][0][1]] = True
    S = _t_backward(An, b, S, t_min=2.5) if S.any() else S
    S = _practical_filter(An, b, S, rel_tol=1e-4) if S.any() else S
    coef = np.zeros(P)
    coef[S] = _ols(An[:, S], b) / sc[S]
    pc = np.zeros(P)
    if pilot.any():
        pc[pilot] = _ols(An[:, pilot], b) / sc[pilot]
    return dict(coef=coef, pilot=pc, nu_noise=nu_noise, nu_res=nu_res, sigma_hat=sig,
                finished=bool(rb["finished"]),
                gap=float(rb["top"][1][0] - rb["top"][0][0]) if len(rb["top"]) > 1 else None)


def restricted_ls(A, b, names):
    idx = [NAMES.index(n) for n in names]
    An, sc = _column_normalize(A)
    c = np.zeros(A.shape[1])
    c[idx] = _ols(An[:, idx], b) / sc[idx]
    return c


def mstls_fit(A, b):
    """WSINDy's MSTLS. Its upper threshold 1/lambda assumes coefficients of order one, which
    WSINDy obtains by rescaling the data. On the raw Silverbox design (stiffness ~ 1.8e5) it
    returns the empty model, so it is run on unit-norm columns and a unit-norm target."""
    An, sc = _column_normalize(A)
    nb = np.linalg.norm(b)
    return mstls(An, b / nb) * nb / sc


def sindy_fit(y, u, win=11):
    """Strong form: Savitzky-Golay derivatives (degree 4, window chosen on validation) and
    STLSQ with the EBIC threshold (the benchmark's SINDy protocol), same library."""
    yd = savgol_filter(y, win, 4, deriv=1, delta=DT)
    ydd = savgol_filter(y, win, 4, deriv=2, delta=DT)
    ud = savgol_filter(u, win, 4, deriv=1, delta=DT)
    cols = []
    for nm, k, G, dG in LIB:
        if nm == "D1[u]":
            cols.append(ud)
        elif k == 1:
            cols.append(dG(y, u) * yd)
        else:
            cols.append(G(y, u))
    e = max(win, 10)
    Ap = np.stack(cols, 1)[e:-e]
    An, bn, un = _normalize(Ap, ydd[e:-e])
    return stlsq_bic(An, bn) / un


def simulate(coef, y0, v0, u, sub=4):
    """y'' = sum_j coef_j term_j(y, y', u) by RK4 with `sub` steps per sample; u linear in
    between samples, u' from central differences (used only if D1[u] is selected)."""
    ud = np.gradient(u, DT)
    c = dict(zip(NAMES, coef))

    def acc(y, v, uu, uud):
        a = c["1"] + c["y"] * y + c["y^2"] * y ** 2 + c["y^3"] * y ** 3 + c["y^4"] * y ** 4 \
            + c["y^5"] * y ** 5 + c["u"] * uu + c["D1[u]"] * uud
        a += (c["D1[y]"] + c["D1[y^2/2]"] * y + c["D1[y^3/3]"] * y ** 2) * v
        return a
    h = DT / sub
    out = np.empty(u.size)
    y, v = y0, v0
    out[0] = y
    for n in range(u.size - 1):
        for s in range(sub):
            f0, f1 = s / sub, (s + 0.5) / sub
            f2 = (s + 1) / sub
            ua = u[n] + f0 * (u[n + 1] - u[n]); uda = ud[n] + f0 * (ud[n + 1] - ud[n])
            ub = u[n] + f1 * (u[n + 1] - u[n]); udb = ud[n] + f1 * (ud[n + 1] - ud[n])
            uc = u[n] + f2 * (u[n + 1] - u[n]); udc = ud[n] + f2 * (ud[n + 1] - ud[n])
            k1y, k1v = v, acc(y, v, ua, uda)
            k2y, k2v = v + 0.5 * h * k1v, acc(y + 0.5 * h * k1y, v + 0.5 * h * k1v, ub, udb)
            k3y, k3v = v + 0.5 * h * k2v, acc(y + 0.5 * h * k2y, v + 0.5 * h * k2v, ub, udb)
            k4y, k4v = v + h * k3v, acc(y + h * k3y, v + h * k3v, uc, udc)
            y += h * (k1y + 2 * k2y + 2 * k3y + k4y) / 6
            v += h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
            if not np.isfinite(y) or abs(y) > 10:
                out[n + 1:] = np.nan
                return out
        out[n + 1] = y
    return out


def rmse_mv(coef, y, u):
    v0 = (y[1] - y[0]) / DT
    ys = simulate(coef, y[0], v0, u)
    e = ys[INIT:] - y[INIT:]
    return float(1e3 * np.sqrt(np.mean(e ** 2))) if np.all(np.isfinite(e)) else float("inf")


def main():
    d = load()
    y, u = d["y"], d["u"]
    tr = d["train"]
    ntr = int(0.8 * tr.size)
    fit_idx, val_idx = tr[:ntr], tr[ntr:]
    out = dict(fs=FS, n_train=int(tr.size), n_test_ms=int(d["test_ms"].size),
               n_arrow=int(d["arrow"].size), y_rms_mv=float(1e3 * np.std(y[tr])), validation={})
    weak = {"CWS": lambda A, b, Ws, yy, uu: cws(A, b, Ws, yy, uu)["coef"],
            "pilot": lambda A, b, Ws, yy, uu: cws(A, b, Ws, yy, uu)["pilot"],
            "MSTLS (WSINDy)": lambda A, b, Ws, yy, uu: mstls_fit(A, b),
            "least squares, all terms": lambda A, b, Ws, yy, uu: restricted_ls(A, b, NAMES),
            "linear second order": lambda A, b, Ws, yy, uu: restricted_ls(A, b, LINEAR)}
    # 1) every method chooses its own tuning parameter on the validation split
    choice = {}
    designs = {W: weak_design(y[fit_idx], u[fit_idx], W) for W in WIDTHS}
    for name, f in weak.items():
        best = None
        for W in WIDTHS:
            A, b, Ws = designs[W]
            c = f(A, b, Ws, y[fit_idx], u[fit_idx])
            e = rmse_mv(c, y[val_idx], u[val_idx]) if np.any(c != 0) else float("inf")
            out["validation"].setdefault(name, {})[str(W)] = e
            print(name, W, "val RMSE mV", e, [n for n, x in zip(NAMES, c) if x != 0], flush=True)
            if best is None or e < best[0]:
                best = (e, W)
        choice[name] = best[1]
    best = None
    for win in (5, 7, 9, 11, 15, 21):
        c = sindy_fit(y[fit_idx], u[fit_idx], win)
        e = rmse_mv(c, y[val_idx], u[val_idx]) if np.any(c != 0) else float("inf")
        out["validation"].setdefault("SINDy (strong form)", {})[str(win)] = e
        print("SINDy", win, "val RMSE mV", e, flush=True)
        if best is None or e < best[0]:
            best = (e, win)
    choice["SINDy (strong form)"] = best[1]
    out["choice"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in choice.items()}
    # 2) refit on all training data and evaluate on the test records
    out["models"] = {}
    for name in list(weak) + ["SINDy (strong form)"]:
        if name == "SINDy (strong form)":
            c = sindy_fit(y[tr], u[tr], choice[name])
        else:
            A, b, Ws = weak_design(y[tr], u[tr], choice[name])
            if name == "CWS":
                r = cws(A, b, Ws, y[tr], u[tr])
                out["cws_info"] = {k: v for k, v in r.items() if k not in ("coef", "pilot")}
                c = r["coef"]
            else:
                c = weak[name](A, b, Ws, y[tr], u[tr])
        rec = dict(terms={n: float(x) for n, x in zip(NAMES, c) if x != 0},
                   n_terms=int(np.sum(c != 0)))
        for split in ("test_ms", "arrow", "arrow_noex"):
            idx = d[split]
            rec[split] = rmse_mv(c, y[idx], u[idx]) if np.any(c != 0) else float("inf")
        out["models"][name] = rec
        print(name, rec, flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
