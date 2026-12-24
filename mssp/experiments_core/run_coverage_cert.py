"""Calibration study with the certified selector.

For every (system, sigma, replicate) and equation, and every true term, record
  * selection flags of the certified selector (full record) and of the temporal split;
  * CLS estimates and standard errors on the selected support (true and estimated noise
    level), on the temporal-split support (selection on the first half, CLS on the second),
    and on the true support (oracle);
  * the supports inside Occam's window: top-5 supports of the exact search whose criterion
    is within log(20) of the best one, with the CLS estimate and standard error of each true
    term on each of them (a term absent from a support gets the degenerate interval {0}).
Output: results_core/coverage_cert_s{shard}.jsonl"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from baselib import (make_data, deployed_design, fit_deployed, corrected_ls_multi,  # noqa: E402
                   sigma_hat, temporal_halves, inference_design, CovEngine)
from wfsel.model import _column_normalize  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.systems import ALL_SYSTEMS  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective, restricted_variance, rho_required  # noqa: E402
from run_benchmark_cert import prune  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
K = int(os.environ.get("CERT_K", "8"))
KAPPA0 = float(os.environ.get("CERT_KAPPA0", "1e-3"))
MULT = float(os.environ.get("CERT_MULT", "2.0"))
NREP = int(os.environ.get("BASE_NREP", "50"))
SIGMAS = (1e-2, 5e-2)
WINDOW = np.log(20.0)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))


def certified(des, t, X, e, A, b, seed, rows=None):
    """Certified selection on the rows `rows` (all when None). Returns the pruned support
    and the top supports with their criterion values."""
    Ar, br = (A, b) if rows is None else (A[rows], b[rows])
    An, sc = _column_normalize(Ar)
    P = An.shape[1]
    fit = fit_deployed(A, b, seed, {"ebic_refine": False, "bootstrap": False}, rows=rows)
    pilot = fit["support"] if fit["support"].any() else fit["map_support"]
    sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    xi = np.zeros(P)
    if pilot.any():
        xi[pilot] = _ols(An[:, pilot], br) / sc[pilot]
    C = CovEngine(des, t, X, e, sh).C(xi, pilot)
    if rows is not None:
        C = C[np.ix_(rows, rows)]
    nu = restricted_variance(C, An)
    rp = br - An[:, pilot] @ _ols(An[:, pilot], br) if pilot.any() else br
    nu = max(nu, float(rp @ rp) / max(len(br) - int(pilot.sum()), 1))
    obj = L0Objective(An, br, nu, MULT * rho_required(P, K, 0.1))
    r = bnb(obj, k=K, kappa0=KAPPA0, m=5, order=default_order(An, br),
            incumbents=[list(np.where(pilot)[0])], time_limit=120)
    S = np.zeros(P, bool)
    S[r["top"][0][1]] = True
    S = prune(An, br, S)
    return S, r["top"], r["finished"]


def one(name, sig, rep):
    sysd, t, X, Xc = make_data(name, sig, 20000 + rep)
    nq = 1 if sysd.second_order else X.shape[1]
    sig_or = [sig * X[:, c].std() for c in range(X.shape[1])]
    sig_es = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        P = len(names)
        truth = sysd.truth[e]
        tidx = np.array([names.index(k) for k in truth])
        tval = np.array([truth[k] for k in truth])
        seed = 20000 + rep + 101 * e
        t0 = time.perf_counter()
        S, top, fin = certified(des, t, X, e, A, b, seed)
        rec = {"system": name, "group": sysd.group, "sigma": sig, "rep": rep, "eq": e,
               "terms": list(truth), "truth": tval.tolist(),
               "sel": S[tidx].astype(int).tolist(), "n_sel": int(S.sum()),
               "exact": int(set(np.where(S)[0]) == set(tidx)), "finished": bool(fin),
               "runtime": time.perf_counter() - t0}
        sets = [sig_or, sig_es]
        A_inf = [inference_design(des, t, X, sg_) for sg_ in sets]
        cl = corrected_ls_multi(des, t, X, e, A_inf, b, S, sets, with_phi=True)
        rec["cls"] = [[float(cl[0][0][j]), float(cl[0][1][j])] for j in tidx]
        rec["cls_est"] = [[float(cl[1][0][j]), float(cl[1][1][j])] for j in tidx]
        # Occam's window over the exact top supports (before pruning)
        Jbest = top[0][0]
        win = []
        for Jv, sup in top:
            if Jv - Jbest > WINDOW:
                continue
            Sw = np.zeros(P, bool)
            Sw[sup] = True
            (xw, sw), = corrected_ls_multi(des, t, X, e, A_inf[:1], b, Sw, [sig_or])
            win.append(dict(dJ=float(Jv - Jbest), sel=Sw[tidx].astype(int).tolist(),
                            cls=[[float(xw[j]), float(sw[j])] for j in tidx]))
        rec["window"] = win
        rec["runnerup_gap"] = float(top[1][0] - Jbest) if len(top) > 1 else None
        # temporal split: certified selection on the first half, CLS on the second
        first, second = temporal_halves(t, des["tau_list"])
        S2, _, _ = certified(des, t, X, e, A, b, seed + 3, rows=first)
        ct = corrected_ls_multi(des, t, X, e, A_inf[:2], b, S2, sets, rows=second,
                                with_phi=True)
        rec["tsplit_sel"] = S2[tidx].astype(int).tolist()
        rec["tsplit"] = [[float(ct[0][0][j]), float(ct[0][1][j])] for j in tidx]
        rec["tsplit_est"] = [[float(ct[1][0][j]), float(ct[1][1][j])] for j in tidx]
        # oracle support
        So = np.zeros(P, bool)
        So[tidx] = True
        co, = corrected_ls_multi(des, t, X, e, A_inf[:1], b, So, [sig_or])
        rec["oracle_cls"] = [[float(co[0][j]), float(co[1][j])] for j in tidx]
        rows.append(rec)
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s.name, sg, rp) for s in ALL_SYSTEMS for sg in SIGMAS for rp in range(NREP)]
    tasks = tasks[SHARD::NSHARD]
    done = set()
    for fn in glob.glob(os.path.join(OUT, "coverage_cert_s*.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            done.add((r["system"], r["sigma"], r["rep"]))
    out = os.path.join(OUT, f"coverage_cert_s{SHARD}.jsonl")
    with open(out, "a") as f:
        for name, sg, rp in tasks:
            if (name, sg, rp) in done:
                continue
            for row in one(name, sg, rp):
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(name, sg, rp, flush=True)
    print("DONE")
