"""EMPS study, part 1: identification on the clean records and the benchmark's cross-test.

Protocol
  * Estimation record DATA_EMPS. Tuning (test-function widths for the weak-form methods, the
    Savitzky-Golay window for strong-form SINDy) uses a split of this record only: fit on the first 75%,
    simulate the benchmark closed loop over the whole record and score the force relative error on the
    last 25%. Each model is then refitted on the whole estimation record.
  * Cross-test record DATA_EMPS_PULSES (never used for fitting or tuning): closed-loop simulation with
    the benchmark controller and relative errors of position, velocity, acceleration and force
    (Simulation_EMPS_Validation.m), and the inverse-model force reconstruction of the benchmark's
    cross-test (Script_IDIM_LS_CTV.m), generalized to every selected term.
  * IDIM-LS (benchmark reference, symmetric and asymmetric friction) uses the benchmark filter settings.
Output: results_mssp/emps_main.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_main.json")
SG_WINDOWS = (21, 31, 51, 81, 121)


def ctv_general(coef, d):
    """Inverse-model force rebuilt from band-passed data for any selected relation:
    F_hat = (qdd - sum_{j != F} xi_j theta_j) / xi_F, decimated as in the benchmark (%)."""
    c = dict(zip(W.NAMES, coef))
    if c["F"] == 0:
        return float("inf")
    qf, dq, ddq = L.bandpass(d["qm"])
    sl = slice(L.N_BORDER - 1, None)
    qf, dq, ddq, F = qf[sl], dq[sl], ddq[sl], d["F"][sl]
    z = (qf - W.Q_MID) / W.Q_HALF
    sg = np.sign(dq)
    theta = {"D1[q]": dq, "D1[g+]": dq * (dq > 0), "s": sg, "1": np.ones_like(dq),
             "z": z, "z^2": z ** 2, "z^3": z ** 3,
             "D1[z^2/2]": z * dq / W.Q_HALF, "s*z": sg * z}
    rhs = ddq - sum(c[n] * th for n, th in theta.items() if c[n] != 0)
    Fh = rhs / c["F"]
    r = L.ndecim()
    yd = L.decimate_matlab(F, r)
    fd = L.decimate_matlab(Fh, r)
    return float(100 * np.linalg.norm(yd - fd) / np.linalg.norm(yd))


def sim_errors(coef_or_accel, d):
    acc = coef_or_accel if callable(coef_or_accel) else W.accel_from_coef(coef_or_accel)
    sim = L.simulate_closed_loop(d, acc)
    return L.sim_relerrs(d, sim), sim


def split_force_error(coef, d, n_fit):
    """Force relative error (%) of the closed-loop simulation on the samples after n_fit."""
    _, sim = sim_errors(coef, d)
    m, s_ = d["F"][n_fit:], d["gtau"] * sim["vir"][n_fit:]
    return float(100 * np.linalg.norm(m - s_) / np.linalg.norm(m)) if np.all(np.isfinite(s_)) \
        else float("inf")


def weak_methods():
    return {
        "CWS": lambda A, b, Ws, q, F, s, gp: W.cws(A, b, Ws, q, F, s, gp),
        "Pilot": lambda A, b, Ws, q, F, s, gp: {"coef": W.cws(A, b, Ws, q, F, s, gp)["pilot"]},
        "MSTLS (WSINDy)": lambda A, b, Ws, q, F, s, gp: {"coef": W.mstls_fit(A, b)},
        "Weak LS, benchmark structure": lambda A, b, Ws, q, F, s, gp:
            {"coef": W.restricted_ls(A, b, W.CORE)},
        "Weak LS, asymmetric structure": lambda A, b, Ws, q, F, s, gp:
            {"coef": W.restricted_ls(A, b, W.CORE_ASYM)},
        "Weak LS, all terms": lambda A, b, Ws, q, F, s, gp:
            {"coef": W.restricted_ls(A, b, W.NAMES)},
    }


def describe(coef):
    terms = {n: float(x) for n, x in zip(W.NAMES, coef) if x != 0}
    ph = W.physical(coef)
    if ph is not None:
        ph = {k: (float(v) if not isinstance(v, list) else v) for k, v in ph.items()}
    return dict(terms=terms, n_terms=len(terms), physical=ph)


def main():
    est, val = L.load("est"), L.load("val")
    N = est["t"].size
    n_fit = int(0.75 * N)
    fit_idx = np.arange(n_fit)
    q, F = est["qm"], est["F"]
    s, gp, tps = W.switching_signals(q)
    out = dict(n=N, n_fit=n_fit, turning_points=tps.tolist(), sigma_hat=W.sigma_hat(q),
               tuning={}, models={}, ref=L.REF, ref_sim=L.REF_SIM, ref_ctv=L.REF_CTV)
    sf, gpf, _ = W.switching_signals(q[fit_idx])
    # 1) tuning on the split of the estimation record
    choice = {}
    designs = {wd: W.weak_design(q[fit_idx], F[fit_idx], sf, gpf, wd) for wd in W.WIDTHS}
    for name, f in weak_methods().items():
        best = None
        for wd in W.WIDTHS:
            A, b, Ws = designs[wd]
            c = f(A, b, Ws, q[fit_idx], F[fit_idx], sf, gpf)["coef"]
            e = split_force_error(c, est, n_fit) if np.any(c != 0) else float("inf")
            out["tuning"].setdefault(name, {})[str(wd)] = dict(err=e, terms=describe(c)["terms"])
            print(name, wd, "split force error %", round(e, 3), list(describe(c)["terms"]), flush=True)
            if best is None or e < best[0]:
                best = (e, wd)
        choice[name] = best[1]
    best = None
    for win in SG_WINDOWS:
        c = W.sindy_fit(q[fit_idx], F[fit_idx], win)
        e = split_force_error(c, est, n_fit) if np.any(c != 0) else float("inf")
        out["tuning"].setdefault("SINDy (strong form)", {})[str(win)] = dict(
            err=e, terms=describe(c)["terms"])
        print("SINDy", win, round(e, 3), list(describe(c)["terms"]), flush=True)
        if best is None or e < best[0]:
            best = (e, win)
    choice["SINDy (strong form)"] = best[1]
    out["choice"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in choice.items()}
    # 2) refit on the whole estimation record, evaluate on both records
    for name in list(weak_methods()) + ["SINDy (strong form)"]:
        if name == "SINDy (strong form)":
            c = W.sindy_fit(q, F, choice[name])
            info = {}
        else:
            A, b, Ws = W.weak_design(q, F, s, gp, choice[name])
            r = weak_methods()[name](A, b, Ws, q, F, s, gp)
            c = r["coef"]
            info = {k: v for k, v in r.items() if k not in ("coef", "pilot")}
        rec = describe(c)
        rec.update(info)
        rec["sim_est"], _ = sim_errors(c, est)
        rec["sim_val"], _ = sim_errors(c, val)
        rec["ctv_est"] = ctv_general(c, est)
        rec["ctv_val"] = ctv_general(c, val)
        out["models"][name] = rec
        print(name, json.dumps({k: rec[k] for k in ("terms", "physical", "sim_val", "ctv_val")},
                               default=float), flush=True)
    # 3) the benchmark reference method
    for name, asym in (("IDIM-LS (benchmark)", False), ("IDIM-LS, asymmetric friction", True)):
        r = L.idim_ls(q, F, asym=asym)
        beta = r["beta"]
        if asym:
            M, Fvp, Fcp, Fvm, Fcm = beta

            def acc(qq, v, FF, k, M=M, Fvp=Fvp, Fcp=Fcp, Fvm=Fvm, Fcm=Fcm):
                fr = (Fvp * v + Fcp) if v > 0 else ((Fvm * v - Fcm) if v < 0 else 0.0)
                return (FF - fr) / M
            ctv_val = L.ctv_relerr(beta, val["qm"], val["F"], asym=True)
            ctv_est = r["relerr"]
            phys = dict(M=M, Fv_plus=Fvp, Fc_plus=Fcp, Fv_minus=Fvm, Fc_minus=Fcm)
        else:
            acc = L.physical_accel(*beta)
            ctv_val = L.ctv_relerr(beta, val["qm"], val["F"])
            ctv_est = r["relerr"]
            phys = dict(M=beta[0], Fv=beta[1], Fc=beta[2], off=beta[3])
        rec = dict(physical={k: float(v) for k, v in phys.items()}, se=r["se"].tolist(),
                   n_terms=len(beta))
        rec["sim_est"], _ = sim_errors(acc, est)
        rec["sim_val"], _ = sim_errors(acc, val)
        rec["ctv_est"], rec["ctv_val"] = ctv_est, ctv_val
        out["models"][name] = rec
        print(name, json.dumps({k: rec[k] for k in ("physical", "sim_val", "ctv_val")}), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print("DONE")


if __name__ == "__main__":
    main()
