"""laboratory records re-analysed.

* Quadrature on the actual timestamps (trapezoid weights), or with every window
  that contains a sampling gap removed, instead of a fixed step.
* The deployed (MAP + pruning) configuration.
* Coefficient stability: fits on the first and second halves of each record.
* Temporal hold-out: fit on the first 70%, forecast the last 30% by integrating
  the recovered ODE from the observed position and the supplied velocity at the
  split point; compare with strong-form SINDy fitted on the same 70%.
* Corrected-LS intervals with the noise level estimated from the record.
The release holds one trajectory per apparatus, so held-out trajectories or
initial conditions are not available."""
import json, os
import numpy as np
from scipy.integrate import solve_ivp
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_os.path.dirname(_HERE), "experiments_base"))
_sys.path.insert(0, _HERE)
import _paths  # noqa: F401
from baselib import fit_deployed, corrected_ls_multi, sigma_hat, full_residual_cov, mstls
from wfsel.model import _column_normalize, _t_backward, _practical_filter
from wfsel.refine import _ols
from bnb import bnb, default_order
from certified import L0Objective, restricted_variance, rho_required
from wfsel.library import build_library, strong_design
from wfsel.weakform import bump_windows, estimate_derivative, smooth_states
from wfsel.baselines import stlsq_bic, _normalize
from run_coverage_lof import cls_lof
from run_apparatus import LIB, load, _predict_acc, _r2

DATA = [("pendulum", "real_pend_a_1.txt", 1, 2),
        ("air track", "real_linear_a_1.txt", 1, 2)]
OPTS = {"ebic_refine": False, "bootstrap": False}
OUT = os.path.join(os.path.dirname(_HERE), "results_core", "lab_cert.json")


def weights(t):
    w = np.empty_like(t)
    w[1:-1] = 0.5 * (t[2:] - t[:-2])
    w[0] = 0.5 * (t[1] - t[0])
    w[-1] = 0.5 * (t[-1] - t[-2])
    return w


def design(feats, t, X, tau_list, mode):
    """Weak design with quadrature 'fixed' (median step), 'trapz' (actual
    timestamps) or 'nogap' (fixed step, windows containing a gap removed).
    Returns A, b, row mask and a design dict usable by corrected_ls_multi."""
    dtm = float(np.median(np.diff(t)))
    wq = weights(t) if mode == "trapz" else np.full(t.size, dtm)
    gaps = np.where(np.diff(t) > 1.5 * dtm)[0]
    A_b, b_b, keep = [], [], []
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
        nrm = 1.0 / np.sqrt(tau)
        b_b.append((ddPsi @ (X[:, 0] * wq)) * nrm)
        cols = []
        for ft in feats:
            if ft.kind == "state":
                cols.append(Psi @ (ft.f(X) * wq))
            elif ft.kind == "deriv":
                cols.append(-(dPsi @ (ft.G(X) * wq)))
        A_b.append(np.stack(cols, axis=1) * nrm)
        support = Psi > 0
        bad = np.zeros(Psi.shape[0], dtype=bool)
        for g in gaps:   # window spans the gap (t_g, t_{g+1})
            bad |= support[:, g] & support[:, g + 1] | (support[:, g] ^ support[:, g + 1])
        keep.append(~bad if mode == "nogap" else np.ones(Psi.shape[0], dtype=bool))
    A, b, keep = np.vstack(A_b), np.concatenate(b_b), np.concatenate(keep)
    des = dict(feats=feats, tau_list=tau_list, order=2)
    return A, b, keep, des, wq


def fit(feats, names, t, X, mode, seed=0, lo=0.0, hi=1.0):
    n = t.size
    sl = slice(int(lo * n), int(hi * n))
    ts, Xs = t[sl], X[sl]
    T = ts[-1] - ts[0]
    tau_list = [0.02 * T, 0.05 * T, 0.10 * T]
    A, b, keep, des, wq = design(feats, ts, Xs, tau_list, mode)
    rows = np.where(keep)[0]
    r = fit_deployed(A, b, seed, OPTS, rows=rows)
    pilot = r["support"] if r["support"].any() else r["map_support"]
    sig = [sigma_hat(Xs[:, 0])]
    # certified selection (same knobs as the benchmark)
    An, scl = _column_normalize(A[rows])
    bn = b[rows]
    xi = np.zeros(An.shape[1])
    if pilot.any():
        xi[pilot] = _ols(An[:, pilot], bn) / scl[pilot]
    C = full_residual_cov(des, ts, Xs, 0, xi, sig, pilot, rows=rows, weights=wq)
    nu = restricted_variance(C, An)
    rp = bn - An[:, pilot] @ _ols(An[:, pilot], bn) if pilot.any() else bn
    nu = max(nu, float(rp @ rp) / max(len(bn) - int(pilot.sum()), 1))
    P = An.shape[1]
    obj = L0Objective(An, bn, nu, 2.0 * rho_required(P, 8, 0.1))
    rb = bnb(obj, k=8, kappa0=1e-3, m=3, order=default_order(An, bn),
             incumbents=[list(np.where(pilot)[0])], time_limit=120)
    S = np.zeros(P, bool)
    S[rb["top"][0][1]] = True
    S = _t_backward(An, bn, S, t_min=2.5) if S.any() else S
    S = _practical_filter(An, bn, S, rel_tol=1e-4) if S.any() else S
    coef = np.zeros(P)
    if S.any():
        coef[S] = _ols(An[:, S], bn) / scl[S]
    r = dict(r, support=S, coef=coef, pilot=[names[j] for j in np.where(pilot)[0]],
             runnerup_gap=float(rb["top"][1][0] - rb["top"][0][0]) if len(rb["top"]) > 1 else None,
             nu_hat=nu)
    (xc, sc), = corrected_ls_multi(des, ts, Xs, 0, A, b, S, [sig], rows=rows,
                                   weights=wq)
    _, _, phi = cls_lof(des, ts, Xs, 0, A, b, S, sig, rows=rows, weights=wq)
    return dict(pilot=r["pilot"], runnerup_gap=r["runnerup_gap"], nu_hat=r["nu_hat"],
                selected={nm: float(c) for nm, c, g in zip(names, r["coef"], S) if g},
                cls={nm: [float(xc[j]), float(sc[j])] for j, nm in enumerate(names) if S[j]},
                phi=phi,
                n_rows=int(rows.size), sigma_hat=sig[0], support=S, coef=r["coef"])


def simulate(names, coef, x0, v0, t):
    def rhs(_, s):
        a = _predict_acc(names, coef, np.array([s[0]]), np.array([s[1]]))[0]
        return [s[1], a]
    sol = solve_ivp(rhs, (t[0], t[-1]), [x0, v0], t_eval=t, rtol=1e-8, atol=1e-10)
    return sol.y[0] if sol.success and sol.y.shape[1] == t.size else np.full(t.size, np.nan)


def sindy_fit(t, q, lo, hi):
    n = t.size
    sl = slice(int(lo * n), int(hi * n))
    ts, qs = t[sl], q[sl]
    dt = float(np.median(np.diff(ts)))
    spec = dict(LIB, deriv=False, deriv_poly=False)
    f2 = build_library(spec, 1)
    n2 = [f.name for f in f2]
    Xs = smooth_states(qs[:, None], dt, 1e-2)
    tgt = estimate_derivative(qs, dt, 1e-2, order=2)
    Ap = strong_design(f2, ts, Xs)
    m = max(5, int(0.02 * ts.size))
    An, bn, un = _normalize(Ap[m:-m], tgt[m:-m])
    return n2, stlsq_bic(An, bn) / un


def main():
    out = {}
    feats = build_library(LIB, 1)
    names = [f.name for f in feats]
    for label, fname, ai, vi in DATA:
        t, C = load(fname)
        q, acc, vel = C[:, 0], C[:, ai], C[:, vi]
        X = q[:, None]
        rec = {"n": int(t.size), "gaps": int((np.diff(t) > 1.5 * np.median(np.diff(t))).sum())}
        for mode in ("fixed", "trapz", "nogap"):
            r = fit(feats, names, t, X, mode)
            rec[mode] = {k: v for k, v in r.items() if k not in ("support", "coef")}
            rec[mode]["r2_acc"] = _r2(_predict_acc(names, r["coef"], q, vel), acc)
        for half, (lo, hi) in (("first_half", (0.0, 0.5)), ("second_half", (0.5, 1.0))):
            r = fit(feats, names, t, X, "trapz", lo=lo, hi=hi)
            rec[half] = {k: v for k, v in r.items() if k not in ("support", "coef")}
        # temporal hold-out: fit on the first 70%, forecast the last 30%
        r = fit(feats, names, t, X, "trapz", lo=0.0, hi=0.7)
        k0 = int(0.7 * t.size)
        th, qh = t[k0:], q[k0:]
        pw = simulate(names, r["coef"], q[k0], vel[k0], th)          # OLS refit (pipeline)
        coef_cls = np.array([r["cls"][nm][0] if nm in r["cls"] else 0.0 for nm in names])
        pc = simulate(names, coef_cls, q[k0], vel[k0], th)            # corrected LS
        n2, xs = sindy_fit(t, q, 0.0, 0.7)
        ps = simulate(n2, xs, q[k0], vel[k0], th)
        # weak-form baseline: WSINDy's MSTLS on the same 70% design (raw columns)
        ts7, X7 = t[:k0], X[:k0]
        T7 = ts7[-1] - ts7[0]
        A7, b7, keep7, _, _ = design(feats, ts7, X7, [0.02 * T7, 0.05 * T7, 0.10 * T7], "trapz")
        r7 = np.where(keep7)[0]
        wm = mstls(A7[r7], b7[r7])
        pm = simulate(names, wm, q[k0], vel[k0], th)
        nrmse = lambda p: float(np.sqrt(np.nanmean((p - qh) ** 2)) / np.std(qh))
        rec["holdout"] = {"wfs_selected": r["selected"],
                          "sindy_selected": {nm: float(c) for nm, c in zip(n2, xs) if abs(c) > 1e-10},
                          "wfs_nrmse": nrmse(pw), "sindy_nrmse": nrmse(ps),
                          "wfs_cls_nrmse": nrmse(pc),
                          "mstls_nrmse": nrmse(pm),
                          "mstls_selected": {nm: float(c) for nm, c in zip(names, wm) if c != 0},
                          "wfs_cls_selected": {nm: v[0] for nm, v in r["cls"].items()},
                          "wfs_r2_acc": _r2(_predict_acc(names, r["coef"], qh, vel[k0:]), acc[k0:]),
                          "sindy_r2_acc": _r2(_predict_acc(n2, xs, qh, vel[k0:]), acc[k0:]),
                          "t_split": float(t[k0]), "n_holdout": int(th.size)}
        out[label] = rec
        print(label, json.dumps({k: rec[k] for k in ("fixed", "trapz", "nogap", "first_half", "second_half")}, default=str)[:900])
        print(label, "holdout", rec["holdout"])
    json.dump(out, open(OUT, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
