"""Sweep the certified selector's knobs (kappa0, penalty multiplier, k) on the benchmark:
F1 of the pruned output and the share of fits that satisfy Theorem 2.
Sharded by BASE_SHARD/BASE_NSHARD; output results_core/sweep_knobs_s{shard}.jsonl"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa
from baselib import make_data, deployed_design, CovEngine, sigma_hat, fit_deployed
from wfsel.model import _column_normalize
from wfsel.metrics import eval_equation
from wfsel.refine import _ols
from wfsel.systems import ALL_SYSTEMS
from certified import certified_select, restricted_variance
import run_benchmark_cert as RB
from theory2 import check_conditions

OUT = os.path.join(os.path.dirname(HERE), "results_core")
SHARD = int(os.environ.get("BASE_SHARD", "0")); NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
GRID = [(k0, mult, k) for k0 in (1e-3, 1e-2) for mult in (1.0, 1.5, 2.0) for k in (8,)]

def main():
    tasks = [(s, sig, seed) for s in ALL_SYSTEMS for sig in (1e-3, 1e-2, 5e-2) for seed in (0, 1)]
    tasks = tasks[SHARD::NSHARD]
    f = open(os.path.join(OUT, f"sweep_knobs_s{SHARD}.jsonl"), "a")
    for sysd, sig, seed in tasks:
        _, t, X, Xc = make_data(sysd.name, sig, seed)
        nq = 1 if sysd.second_order else X.shape[1]
        for e in range(nq):
            des = deployed_design(sysd, t, X, e, sig)
            A, b, names = des["A"], des["b"], des["names"]
            An, sc = _column_normalize(A); P = An.shape[1]
            truth = sysd.truth[e]
            fit = fit_deployed(A, b, seed=seed + 101 * e, opts={"ebic_refine": False, "bootstrap": False})
            Sp = fit["support"]
            pilot = Sp if Sp.any() else fit["map_support"]
            sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
            xip = np.zeros(P)
            if pilot.any(): xip[pilot] = _ols(An[:, pilot], b) / sc[pilot]
            Ch = CovEngine(des, t, X, e, sh).C(xip, pilot)
            nu_hat = restricted_variance(Ch, An)
            rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
            nu_use = max(nu_hat, float(rp @ rp) / max(len(b) - int(pilot.sum()), 1))
            RB.K = 8
            th = RB.theory_inputs(sysd, t, X, Xc, e, sig, des, An, sc, b)
            row = dict(system=sysd.name, sigma=sig, seed=seed, eq=e, P=P,
                       f1_primary=eval_equation(names, Sp, np.ones(P), truth)["f1"])
            for k0, mult, k in GRID:
                r = certified_select(An, b, nu_use, k=k, kappa0=k0, delta=0.1, m=1,
                                     incumbents=[list(np.where(pilot)[0])], time_limit=60)
                rho = r["rho"] * mult
                if mult != 1.0:
                    from certified import L0Objective
                    from bnb import bnb, default_order
                    obj = L0Objective(An, b, nu_use, rho)
                    r = bnb(obj, k=k, kappa0=k0, m=1, order=default_order(An, b),
                            incumbents=[list(np.where(pilot)[0])], time_limit=60)
                S = np.zeros(P, bool); S[r["top"][0][1]] = True
                Spr = RB.prune(An, b, S.copy())
                in_sp = th["kappa_S"] >= k0 and th["s"] <= k
                cd = check_conditions(th, nu_use, rho, k=k, kappa0=k0, delta=0.1, time_limit=20)
                tag = f"k0={k0:g},m={mult:g},k={k}"
                row[tag] = dict(f1=eval_equation(names, Spr, np.ones(P), truth)["f1"],
                                exact=int(set(names[j] for j in np.where(Spr)[0]) == set(truth)),
                                c1=bool(cd.get("c1_ok")), c2=bool(cd.get("c2_ok")),
                                c1_ratio=cd.get("c1_ratio"), th2=cd.get("th2"),
                                ok=bool(cd.get("c1_ok") and cd.get("c2_ok") and in_sp and th["prune_ok"]),
                                fin=r["finished"])
            f.write(json.dumps(row) + "\n"); f.flush()
            print(sysd.name, sig, seed, e, flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
