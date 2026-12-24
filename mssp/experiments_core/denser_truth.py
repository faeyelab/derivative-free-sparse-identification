"""Sparsity bias and library misspecification.

(1) Denser truth. For every equation whose two-point bound (competitor_lb.py) reaches 0.05,
    the competitor model (one true term replaced by at most two library terms, coefficients
    from the noise-free weak-form fit) is simulated and used as the TRUE system. The pilot and
    CWS are run with the unchanged library and scored against the competitor's support.
(2) Missing term. For the same equations the dropped true term is removed from the library
    and both selectors are run on the original system. We record what replaces the term and a
    lack-of-fit index RSS / ((M - |S|) nu_hat) on the selected support.
Noise levels 1e-3, 1e-2, 5e-2, five seeds. Output: results_core/denser_truth.jsonl"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from baselib import deployed_design, CovEngine, sigma_hat, fit_deployed, library  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.systems import SYSTEMS_BY_NAME, simulate, add_noise  # noqa: E402
from wfsel.weakform import weak_design, default_tau_list  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective, restricted_variance, rho_required  # noqa: E402
from run_benchmark_cert import prune  # noqa: E402
from competitor_lb import competitor_rhs, simulate_with  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
K, K0, MULT = 8, 1e-3, 2.0


def select(A, b, t, X, e, des, seed):
    An, sc = _column_normalize(A)
    P, M = An.shape[1], An.shape[0]
    fit = fit_deployed(A, b, seed=seed, opts={"ebic_refine": False, "bootstrap": False})
    pilot = fit["support"] if fit["support"].any() else fit["map_support"]
    xip = np.zeros(P)
    if pilot.any():
        xip[pilot] = _ols(An[:, pilot], b) / sc[pilot]
    rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
    sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    nu = max(restricted_variance(CovEngine(des, t, X, e, sh).C(xip, pilot), An),
             float(rp @ rp) / max(M - int(pilot.sum()), 1))
    obj = L0Objective(An, b, nu, MULT * rho_required(P, K, 0.1))
    r = bnb(obj, k=K, kappa0=K0, m=1, order=default_order(An, b),
            incumbents=[list(np.where(pilot)[0])], time_limit=120)
    S = np.zeros(P, bool)
    S[r["top"][0][1]] = True
    S = prune(An, b, S)
    lof = obj.rss(list(np.where(S)[0])) / (max(M - int(S.sum()), 1) * nu)
    return fit["support"], S, lof


def f1(sel, truth):
    sel, truth = set(sel), set(truth)
    tp = len(sel & truth)
    if tp == 0:
        return 0.0 if (sel or truth) else 1.0
    p, r = tp / len(sel), tp / len(truth)
    return 2 * p * r / (p + r)


def main():
    comps = [json.loads(l) for l in open(os.path.join(OUT, "competitor_lb.jsonl"))]
    comps = [c for c in comps if c["lb"] and max(c["lb"].values()) >= 0.05]
    f = open(os.path.join(OUT, "denser_truth.jsonl"), "w")
    for c in comps:
        sysd = SYSTEMS_BY_NAME[c["system"]]
        e = c["eq"]
        # competitor coefficients from the noise-free design (as in competitor_lb.py)
        d0 = simulate(sysd, seed=0)
        Xc0 = d0["X"] if not sysd.second_order else d0["X"][:, :1]
        t0 = d0["t"]
        des0 = deployed_design(sysd, t0, Xc0, e, 0.0)
        A0, b0, names = des0["A"], des0["b"], des0["names"]
        An0, sc0 = _column_normalize(A0)
        S_c = [names.index(n) for n in c["competitor"]]
        w = np.zeros(len(names))
        w[S_c] = np.linalg.lstsq(An0[:, S_c], b0, rcond=None)[0] / sc0[S_c]
        rhs = competitor_rhs(sysd, e, des0["feats"], w)
        for sig in (1e-3, 1e-2, 5e-2):
            for seed in range(5):
                # (1) denser truth: simulate the competitor
                Yc = simulate_with(sysd, rhs, seed=seed)
                if Yc is None:
                    continue
                Xo = add_noise(Yc, sig, seed=seed)
                des = deployed_design(sysd, t0, Xo, e, sig)
                Sp, Sw, lof = select(des["A"], des["b"], t0, Xo, e, des, seed + 101 * e)
                selp = [names[j] for j in np.where(Sp)[0]]
                selw = [names[j] for j in np.where(Sw)[0]]
                rec = dict(kind="denser", system=c["system"], eq=e, sigma=sig, seed=seed,
                           truth=c["competitor"], sparse_model=c["truth"],
                           f1_pilot=f1(selp, c["competitor"]), f1_cws=f1(selw, c["competitor"]),
                           cws_selected=selw, cws_is_sparse_model=int(set(selw) == set(c["truth"])),
                           lof=lof)
                f.write(json.dumps(rec) + "\n")
                # (2) missing term: original system, dropped term removed from the library
                d = simulate(sysd, seed=seed)
                Xt = d["X"] if not sysd.second_order else d["X"][:, :1]
                Xo = add_noise(Xt, sig, seed=seed)
                feats = [ft for ft in library(sysd, Xo.shape[1]) if ft.name != c["dropped"]]
                order = 2 if sysd.second_order else 1
                tau = default_tau_list(sysd.T)
                A, b, _, _ = weak_design(feats, t0, Xo, target_channel=e, target_order=order,
                                         tau_list=tau)
                desm = dict(feats=feats, tau_list=tau, order=order, A_raw=A, p=4)
                Sp, Sw, lof = select(A, b, t0, Xo, e, desm, seed + 101 * e)
                nm = [ft.name for ft in feats]
                rest = [k for k in c["truth"] if k != c["dropped"]]
                selw = [nm[j] for j in np.where(Sw)[0]]
                rec = dict(kind="missing", system=c["system"], eq=e, sigma=sig, seed=seed,
                           dropped=c["dropped"], remaining_truth=rest, cws_selected=selw,
                           kept_remaining=int(set(rest) <= set(selw)),
                           substitutes=[s for s in selw if s not in rest], lof=lof)
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(c["system"], e, sig, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
