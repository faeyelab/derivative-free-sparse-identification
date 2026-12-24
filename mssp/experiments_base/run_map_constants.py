"""per-term penalty of the deployed spike-and-slab MAP against the
sufficient penalty of Theorem 1.

rho_lo(MAP) = log((1-pi0)/pi0) + 0.5 log(1 + tau0^2 kappa / sigma2) with kappa
replaced by kappa_{S*} >= kappa (true support, unit-norm columns), so the value
reported is an UPPER bound on rho_lo; the sufficient value
10 log P + 4 log(3/delta) + 1/kappa uses 1/kappa_{S*} <= 1/kappa, a LOWER bound.
If the first is below the second, the theorem's condition fails for certain."""
import json, os
import numpy as np
import _paths  # noqa: F401
from baselib import make_data, deployed_design
from wfsel.bayes import collapsed_gibbs
from wfsel.model import _column_normalize
from wfsel.systems import ALL_SYSTEMS

PI0, DELTA = 0.1, 0.1
OUT = os.path.join(_paths.OUT, "map_constants.jsonl")
with open(OUT, "w") as f:
    for sysd in ALL_SYSTEMS:
        for sig in (1e-3, 1e-2, 5e-2):
            _, t, X, _ = make_data(sysd.name, sig, 0)
            nq = 1 if sysd.second_order else X.shape[1]
            for e in range(nq):
                des = deployed_design(sysd, t, X, e, sig)
                An, _ = _column_normalize(des["A"])
                b = des["b"]
                P = An.shape[1]
                _, _, info = collapsed_gibbs(An, b, pi_0=PI0, n_iter=60, n_chains=1, seed=e)
                s2, tau0 = info["sigma2"], info["tau_0"]
                idx = [des["names"].index(k) for k in sysd.truth[e]]
                kap = float(np.linalg.eigvalsh(An[:, idx].T @ An[:, idx])[0])
                lo = np.log((1 - PI0) / PI0) + 0.5 * np.log1p(tau0 ** 2 * kap / s2)
                hi = np.log((1 - PI0) / PI0) + 0.5 * np.log1p(tau0 ** 2 / s2)
                need = 10 * np.log(P) + 4 * np.log(3 / DELTA) + 1 / max(kap, 1e-300)
                f.write(json.dumps(dict(system=sysd.name, sigma=sig, eq=e, P=P, kappa=kap,
                                        rho_lo=float(lo), rho_hi=float(hi), need=float(need),
                                        fails=int(lo < need))) + "\n")
print("done")
