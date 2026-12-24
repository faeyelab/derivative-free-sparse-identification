"""Diagnostic for Section VI: the conditions of Theorem 2 recomputed with the design-noise
terms set to zero (eta_m = chi = beta = 0), i.e. the noise-free-design version of the same
conditions, for the same fits, criterion and search space as the certified selector.
The difference to the full conditions is the share lost to design noise.
Output: results_core/theory_clean_s{shard}.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa
from baselib import make_data, deployed_design, CovEngine, sigma_hat, fit_deployed
from wfsel.model import _column_normalize
from wfsel.refine import _ols
from wfsel.systems import ALL_SYSTEMS
from certified import restricted_variance, rho_required
import run_benchmark_cert as RB
import theory3 as T3

OUT = os.path.join(os.path.dirname(HERE), "results_core")
SHARD = int(os.environ.get("BASE_SHARD", "0")); NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
SIG = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2]


def main():
    tasks = [(s, sg, sd) for s in ALL_SYSTEMS for sg in SIG for sd in range(5)][SHARD::NSHARD]
    f = open(os.path.join(OUT, f"theory_clean_s{SHARD}.jsonl"), "a")
    for sysd, sig, seed in tasks:
        _, t, X, Xc = make_data(sysd.name, sig, seed)
        nq = 1 if sysd.second_order else X.shape[1]
        for e in range(nq):
            des = deployed_design(sysd, t, X, e, sig)
            A, b = des["A"], des["b"]
            An, sc = _column_normalize(A)
            P = An.shape[1]
            fit = fit_deployed(A, b, seed=seed + 101 * e, opts={"ebic_refine": False, "bootstrap": False})
            pilot = fit["support"] if fit["support"].any() else fit["map_support"]
            sh = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
            xip = np.zeros(P)
            if pilot.any():
                xip[pilot] = _ols(An[:, pilot], b) / sc[pilot]
            nu = restricted_variance(CovEngine(des, t, X, e, sh).C(xip, pilot), An)
            rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
            nu = max(nu, float(rp @ rp) / max(len(b) - int(pilot.sum()), 1))
            rho = RB.MULT * rho_required(P, RB.K, RB.DELTA)
            th = RB.theory_inputs(sysd, t, X, Xc, e, sig, des, An, sc, b)
            th0 = dict(th)
            th0["eta_m"] = [0.0] * len(th["eta_m"])
            th0["chi"], th0["beta"] = 0.0, 0.0
            cd = T3.check_conditions(th, nu, rho, k=RB.K, kappa0=RB.KAPPA0, delta=RB.DELTA, time_limit=20)
            cd0 = T3.check_conditions(th0, nu, rho, k=RB.K, kappa0=RB.KAPPA0, delta=RB.DELTA, time_limit=20)
            ok = lambda c: bool(c.get("c1_ok") and c.get("c2_ok") and th["in_space"] and th["prune_ok"])
            f.write(json.dumps(dict(system=sysd.name, sigma=sig, seed=seed, eq=e,
                                    full_ok=ok(cd), clean_ok=ok(cd0),
                                    c1=bool(cd.get("c1_ok")), c2=bool(cd.get("c2_ok")),
                                    c1_clean=bool(cd0.get("c1_ok")), c2_clean=bool(cd0.get("c2_ok")),
                                    in_space=th["in_space"], prune_ok=th["prune_ok"])) + "\n")
            f.flush()
        print(sysd.name, sig, seed, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
