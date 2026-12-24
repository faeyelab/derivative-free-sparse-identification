"""Ratio of the residual variance in the library directions (nu_lib) to the average row
variance tr(C)/M and to the sampler's ridge estimate, all systems, sigma = 1e-2, seeds 0-4.
Output: results_core/nu_ratio.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa
from baselib import make_data, deployed_design, CovEngine
from wfsel.model import _column_normalize
from wfsel.bayes import estimate_sigma2
from wfsel.systems import ALL_SYSTEMS
from certified import restricted_variance
OUT = os.path.join(os.path.dirname(HERE), "results_core", "nu_ratio.jsonl")
with open(OUT, "w") as f:
    for s in ALL_SYSTEMS:
        for seed in range(5):
            _, t, X, Xc = make_data(s.name, 1e-2, seed)
            for e in range(1 if s.second_order else X.shape[1]):
                des = deployed_design(s, t, X, e, 1e-2)
                desc = deployed_design(s, t, Xc, e, 0.0)
                An, sc = _column_normalize(des["A"])
                names = des["names"]
                xi = np.zeros(len(names))
                for k, v in s.truth[e].items():
                    xi[names.index(k)] = v
                sig = [1e-2 * Xc[:, c].std() for c in range(X.shape[1])]
                C = CovEngine(desc, t, Xc, e, sig).C(xi, xi != 0)
                nu = restricted_variance(C, desc["A"] / sc[None, :])
                f.write(json.dumps(dict(system=s.name, seed=seed, eq=e, nu_lib=nu,
                                        avg=float(np.trace(C) / C.shape[0]),
                                        ridge=estimate_sigma2(An, des["b"]))) + "\n")
        print(s.name, flush=True)
print("DONE")
