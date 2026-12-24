"""Ablation inside CWS.

Same 740 fits, same pilot, same pruning; one component changed at a time:
  cws      nu_hat = nu_lib estimate, rho = 2 rho_req, exact search over S(8, 1e-3)
  nu_avg   nu = tr(C_hat)/M (row-average residual variance) instead of nu_lib
  nu_ridge nu = the sampler's ridge residual variance (sigma_bar^2)
  pen_bic  rho = (1/2) log M                      (BIC-type penalty per term)
  pen_ebic rho = (1/2)(log M + 2 log P)           (EBIC, gamma = 1)
  greedy   forward stepwise minimization of J instead of the exact search
  nokappa  kappa0 = 0 (no conditioning constraint), exact search
  sig_true C built with the true noise levels instead of the fourth-difference estimates
Output: results_core/ablate_cws_s{shard}.jsonl"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from baselib import make_data, deployed_design, CovEngine, sigma_hat, fit_deployed  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from wfsel.metrics import eval_equation  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.systems import ALL_SYSTEMS  # noqa: E402
from bnb import bnb, default_order, lam_min  # noqa: E402
from certified import L0Objective, restricted_variance, rho_required  # noqa: E402
from run_benchmark_cert import prune  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
K, K0, MULT, TL = 8, 1e-3, 2.0, 120.0


def greedy(obj, k, kappa0):
    S = []
    cur = obj.J(S)
    while len(S) < k:
        best, bj = None, cur
        for j in range(obj.P):
            if j in S:
                continue
            T = S + [j]
            if kappa0 > 0 and lam_min(obj.G, T) < kappa0:
                continue
            v = obj.J(T)
            if v < bj:
                best, bj = j, v
        if best is None:
            break
        S.append(best)
        cur = bj
    return sorted(S)


def run(sysd, sig, seed):
    _, t, X, Xc = make_data(sysd.name, sig, seed)
    nq = 1 if sysd.second_order else X.shape[1]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        An, sc = _column_normalize(A)
        P, M = An.shape[1], An.shape[0]
        truth = sysd.truth[e]
        fit = fit_deployed(A, b, seed=seed + 101 * e, opts={"ebic_refine": False, "bootstrap": False})
        pilot = fit["support"] if fit["support"].any() else fit["map_support"]
        xip = np.zeros(P)
        if pilot.any():
            xip[pilot] = _ols(An[:, pilot], b) / sc[pilot]
        rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
        floor = float(rp @ rp) / max(M - int(pilot.sum()), 1)
        sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
        st = [sig * X[:, c].std() for c in range(X.shape[1])]
        C = CovEngine(des, t, X, e, sh).C(xip, pilot)
        nu_lib = max(restricted_variance(C, An), floor)
        nu_avg = max(float(np.trace(C)) / M, floor)
        nu_ridge = float(fit["info"]["sigma2"])
        if sig > 0:
            Ct = CovEngine(des, t, X, e, st).C(xip, pilot)
            nu_true = max(restricted_variance(Ct, An), floor)
        else:
            nu_true = nu_lib
        rho = MULT * rho_required(P, K, 0.1)
        var = {"cws": (nu_lib, rho, K0, "exact"), "nu_avg": (nu_avg, rho, K0, "exact"),
               "nu_ridge": (nu_ridge, rho, K0, "exact"),
               "pen_bic": (nu_lib, 0.5 * np.log(M), K0, "exact"),
               "pen_ebic": (nu_lib, 0.5 * (np.log(M) + 2 * np.log(P)), K0, "exact"),
               "greedy": (nu_lib, rho, K0, "greedy"), "nokappa": (nu_lib, rho, 0.0, "exact"),
               "sig_true": (nu_true, rho, K0, "exact")}
        row = dict(system=sysd.name, group=sysd.group, sigma=sig, seed=seed, eq=e, P=P,
                   f1_pilot=eval_equation(names, fit["support"], np.ones(P), truth)["f1"])
        for tag, (nu, rh, k0, how) in var.items():
            obj = L0Objective(An, b, nu, rh)
            if how == "exact":
                r = bnb(obj, k=K, kappa0=k0, m=1, order=default_order(An, b),
                        incumbents=[list(np.where(pilot)[0])], time_limit=TL)
                Sl, fin = r["top"][0][1], r["finished"]
            else:
                Sl, fin = greedy(obj, K, k0), True
            S = np.zeros(P, bool)
            S[Sl] = True
            S = prune(An, b, S)
            row[tag] = dict(f1=eval_equation(names, S, np.ones(P), truth)["f1"],
                            exact=int(set(names[j] for j in np.where(S)[0]) == set(truth)),
                            size=int(S.sum()), finished=bool(fin))
        rows.append(row)
    return rows


if __name__ == "__main__":
    tasks = [(s, sg, sd) for s in ALL_SYSTEMS for sg in (0.0, 1e-3, 1e-2, 5e-2) for sd in range(5)]
    tasks = tasks[SHARD::NSHARD]
    out = os.path.join(OUT, f"ablate_cws_s{SHARD}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out):
            d = json.loads(l)
            done.add((d["system"], d["sigma"], d["seed"]))
    with open(out, "a") as f:
        for sysd, sg, sd in tasks:
            if (sysd.name, sg, sd) in done:
                continue
            for row in run(sysd, sg, sd):
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(sysd.name, sg, sd, flush=True)
    print("DONE")
