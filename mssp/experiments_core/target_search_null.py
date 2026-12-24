"""Null calibration of the residual test of target_search.py.

Cart-pole with cart friction, target D_t^2 x on its true support {D_t^2 sin(th), D_t x, F},
which is an exact relation (noise-free floor at quadrature level). Over 200 independent noise
draws at sigma = 1e-3 and 1e-2, record RSS / E[RSS] and the Satterthwaite p-value. A
calibrated test rejects in about 1% of draws at level 0.01.
Output: results_core/target_search_null.json"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
import _paths  # noqa: F401,E402
import mech_systems as MS  # noqa: E402
import target_search as TS  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core", "target_search_null.json")


def main():
    s = MS.cartpole(True)
    t, Y0, Fin = s["t"], s["Y"], s["F"]
    lib = TS.library_of(s, t, Y0, Fin)
    tg = [c for c in lib if c[0] == "D2[x]"][0]
    L = [c for c in lib if c[0] != "D2[x]"]
    names = [c[0] for c in L]
    S = [names.index(n) for n in ("D2[sin th]", "D1[x]", "F")]
    out = {}
    for gi, sig in enumerate((1e-3, 1e-2)):
        rs, ps = [], []
        for seed in range(200):
            rng = np.random.default_rng([99, gi, seed])
            Y = Y0 + sig * Y0.std(0)[None, :] * rng.standard_normal(Y0.shape)
            A, b = MS.design(t, Y, L, tg, Fin)
            An, sc = _column_normalize(A)
            st = TS.gof(t, Y, L, tg, Fin, An, sc, b, S)
            rs.append(st["ratio"])
            ps.append(st["p"])
        rs, ps = np.array(rs), np.array(ps)
        out[str(sig)] = dict(n=int(rs.size), ratio_median=float(np.median(rs)),
                             ratio_q95=float(np.quantile(rs, 0.95)),
                             reject_001=float(np.mean(ps < 0.01)),
                             reject_005=float(np.mean(ps < 0.05)))
        print(sig, out[str(sig)], flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
