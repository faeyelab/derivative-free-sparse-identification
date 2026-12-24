"""Main benchmark with the certified selector and the quantities of Theorem 2.

For every (system, sigma, seed, equation) of the 20-system benchmark:
  * pilot: Gibbs best visited support + pruning;
    exact mode of the Gibbs objective by branch and bound (sampler verification on every
    library size, with a certified gap where the search stops early);
  * certified: starts from the pilot; noise levels from fourth differences; WENDy
    covariance at the pilot OLS fit; nu_hat = restricted variance on the library span
    (floored by the pilot residual variance); exact minimizer of
    RSS/(2 nu_hat) + rho |S| over S(k, kappa0) by branch and bound; pruning;
    run for rho(delta_m) with delta_m in {0.1, 0.01};
  * Theorem 2 quantities (sigma > 0): true C at xi*, nu_lib, eta (Frobenius bound of the
    observed-minus-clean design over k columns), theta, q_A, beta = ||Delta||, r_bar,
    (C1) margins, Sep_min and a certified lower bound on min Sep over supports missing a
    true term, pruning condition on S*, kappa(S*), and outcomes.
Sharded by BASE_SHARD / BASE_NSHARD. Output results_core/bench_cert_s{shard}.jsonl"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from baselib import make_data, deployed_design, CovEngine, sigma_hat, fit_deployed  # noqa: E402
from wfsel.model import _column_normalize, _t_backward, _practical_filter  # noqa: E402
from wfsel.metrics import eval_equation  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.systems import ALL_SYSTEMS  # noqa: E402
from bnb import Objective, bnb, default_order, lam_min  # noqa: E402
from certified import (L0Objective, certified_select, restricted_variance,  # noqa: E402
                       rho_required)
import theory3 as T3  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
SIGMAS = [float(x) for x in os.environ.get("SIGMAS", "0,1e-3,1e-2,5e-2").split(",")]
PREFIX = os.environ.get("OUT_PREFIX", "bench_cert")
SKIP_MODE = os.environ.get("SKIP_MODE", "0") == "1"
SKIP_THEORY = os.environ.get("SKIP_THEORY", "0") == "1"
SEEDS = [0, 1, 2, 3, 4]
K = int(os.environ.get("CERT_K", "8"))
KAPPA0 = float(os.environ.get("CERT_KAPPA0", "1e-3"))
MULT = float(os.environ.get("CERT_MULT", "2.0"))
DELTA = 0.1
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
TL = float(os.environ.get("BNB_TL", "120"))


def prune(An, b, S):
    if S.any():
        S = _t_backward(An, b, S, t_min=2.5)
    if S.any():
        S = _practical_filter(An, b, S, rel_tol=1e-4)
    return S


def tstats(An, b, idx):
    As = An[:, idx]
    beta = np.linalg.lstsq(As, b, rcond=None)[0]
    r = b - As @ beta
    s2 = max(float(r @ r) / max(As.shape[0] - len(idx), 1), 1e-300)
    cov = s2 * np.linalg.inv(As.T @ As + 1e-12 * np.eye(len(idx)))
    t = np.abs(beta) / np.sqrt(np.maximum(np.diag(cov), 1e-300))
    contrib = np.array([np.linalg.norm(beta[i] * As[:, i]) for i in range(len(idx))]) \
        / (np.linalg.norm(b) + 1e-300)
    return t, contrib


def theory_inputs(sysd, t, X, Xc, e, sig, des, An, sc, b):
    """Clean design in the observed column scale, true covariance and realized linear
    residual, for theory2.theory_base."""
    names = des["names"]
    P = len(names)
    desc = deployed_design(sysd, t, Xc, e, 0.0)
    Ac = desc["A"] / sc[None, :]
    bc = desc["b"]
    xi = np.zeros(P)
    for kk, v in sysd.truth[e].items():
        xi[names.index(kk)] = v
    sup = xi != 0
    sigmas = [sig * Xc[:, c].std() for c in range(X.shape[1])]
    eng = CovEngine(desc, t, Xc, e, sigmas)
    C = eng.C(xi, sup)
    eps = X - Xc
    rho_lin = np.zeros(len(b))
    for c in range(X.shape[1]):
        if sigmas[c] > 0:
            rho_lin += eng.R(xi, sup, c) @ eps[:, c]
    base = T3.theory_base(Ac, bc, An, b, xi * sc, sup, C, rho_lin, K)
    idx = list(np.where(sup)[0])
    tS, contribS = tstats(An, b, idx)
    base["kappa_S"] = float(lam_min(An.T @ An, idx))
    Acn = base.pop("_Ac", None)
    base["in_space"] = bool(base["kappa_S"] >= KAPPA0 and len(idx) <= K)
    base["prune_ok"] = bool(tS.min() >= 2.5 and contribS.min() >= 1e-4)
    base["min_t"] = float(tS.min())
    return base


def run(sysd, sig, seed):
    _, t, X, Xc = make_data(sysd.name, sig, seed)
    nq = 1 if sysd.second_order else X.shape[1]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        An, sc = _column_normalize(A)
        P = An.shape[1]
        truth = sysd.truth[e]
        f1 = lambda S: eval_equation(names, S, np.ones(P), truth)["f1"]
        exact = lambda S: int(set(names[j] for j in np.where(S)[0]) == set(truth))
        row = dict(system=sysd.name, group=sysd.group, sigma=sig, seed=seed, eq=e, P=P,
                   s=len(truth))
        # ---- pilot
        t0 = time.perf_counter()
        fit = fit_deployed(A, b, seed=seed + 101 * e,
                           opts={"ebic_refine": False, "bootstrap": False})
        row["t_primary"] = time.perf_counter() - t0
        Sp = fit["support"]
        row["f1_primary"] = f1(Sp)
        row["exact_primary"] = exact(Sp)
        info = fit["info"]
        gobj = Objective(An, b, info["sigma2"], info["tau_0"] ** 2, 0.1)
        gz = list(np.where(info["map_z"])[0])
        if not SKIP_MODE:
            t0 = time.perf_counter()
            rg = bnb(gobj, k=P, kappa0=0.0, m=2, order=default_order(An, b), incumbents=[gz],
                     max_nodes=500_000, time_limit=TL)
            row["t_bnb_mode"] = time.perf_counter() - t0
            row["mode_finished"] = rg["finished"]
            row["mode_gap"] = rg["gap"]
            row["sampler_is_mode"] = int(sorted(gz) == rg["top"][0][1])
            row["sampler_J_minus_best"] = float(gobj.J(gz) - rg["top"][0][0])
            Sm = np.zeros(P, bool)
            Sm[rg["top"][0][1]] = True
            row["f1_mode_pruned"] = f1(prune(An, b, Sm))
        # ---- certified
        pilot = Sp if Sp.any() else fit["map_support"]
        sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
        xip = np.zeros(P)
        if pilot.any():
            xip[pilot] = _ols(An[:, pilot], b) / sc[pilot]
        eng = CovEngine(des, t, X, e, sh)
        Ch = eng.C(xip, pilot)
        nu_hat = restricted_variance(Ch, An)
        rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
        nu_floor = float(rp @ rp) / max(len(b) - int(pilot.sum()), 1)
        nu_use = max(nu_hat, nu_floor)
        row.update(nu_hat=nu_hat, nu_floor=nu_floor, floor_binds=int(nu_floor > nu_hat))
        th = theory_inputs(sysd, t, X, Xc, e, sig, des, An, sc, b) if (sig > 0 and not SKIP_THEORY) else None
        if th is not None:
            row["theory"] = {kk: v for kk, v in th.items() if not kk.startswith("_")}
        for tag in ("cert",):
            t0 = time.perf_counter()
            rho = MULT * rho_required(P, K, DELTA)
            obj0 = L0Objective(An, b, nu_use, rho)
            r = bnb(obj0, k=K, kappa0=KAPPA0, m=3, order=default_order(An, b),
                    incumbents=[list(np.where(pilot)[0])], time_limit=TL)
            r["rho"], r["obj"] = rho, obj0
            tt = time.perf_counter() - t0
            S = np.zeros(P, bool)
            S[r["top"][0][1]] = True
            Spr = prune(An, b, S.copy())
            obj = r["obj"]
            idxS = list(np.where([n in truth for n in names])[0])
            in_space = len(idxS) <= K and lam_min(obj.G, idxS) >= KAPPA0
            row[f"{tag}_rho"] = r["rho"]
            row[f"{tag}_t"] = tt + row["t_primary"]
            row[f"{tag}_finished"] = r["finished"]
            row[f"{tag}_gap"] = r["gap"]
            row[f"{tag}_f1_unpruned"] = f1(S)
            row[f"{tag}_exact_unpruned"] = exact(S)
            row[f"{tag}_f1"] = f1(Spr)
            row[f"{tag}_exact"] = exact(Spr)
            row[f"{tag}_size"] = int(Spr.sum())
            coef = np.zeros(P)
            if Spr.any():
                coef[Spr] = _ols(An[:, Spr], b) / sc[Spr]
            ev = eval_equation(names, Spr, coef, truth)
            row[f"{tag}_coef_err"] = float(ev["coef_err"])
            row[f"{tag}_search_time"] = tt
            row[f"{tag}_selected"] = [names[j] for j in np.where(Spr)[0]]
            row[f"{tag}_J_true_minus_best"] = float(obj.J(idxS) - r["top"][0][0]) if in_space else None
            row[f"{tag}_runnerup_gap"] = float(r["top"][1][0] - r["top"][0][0]) if len(r["top"]) > 1 else None
            if th is not None:
                cd = T3.check_conditions(th, nu_use, r["rho"], k=K, kappa0=KAPPA0, delta=DELTA,
                                         time_limit=TL / 4)
                cd["all_ok"] = bool(cd.get("c1_ok") and cd.get("c2_ok") and th["in_space"]
                                    and th["prune_ok"])
                row[f"{tag}_cond"] = cd
        rows.append(row)
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s_, sig, seed) for s_ in ALL_SYSTEMS for sig in SIGMAS for seed in SEEDS]
    tasks = tasks[SHARD::NSHARD]
    out = os.path.join(OUT, f"{PREFIX}_s{SHARD}.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            d = json.loads(line)
            done.add((d["system"], d["sigma"], d["seed"]))
    with open(out, "a") as f:
        for sysd, sig, seed in tasks:
            if (sysd.name, sig, seed) in done:
                continue
            for row in run(sysd, sig, seed):
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(sysd.name, sig, seed, flush=True)
    print("DONE")
