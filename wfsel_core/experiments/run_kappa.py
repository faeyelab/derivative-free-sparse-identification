"""Restricted-eigenvalue study: kappa with vs. without the
derivative columns, on every Group-A system plus Hopf, across noise."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wfsel.systems import SYSTEMS_BY_NAME, simulate, add_noise
from wfsel.library import build_library
from wfsel.weakform import default_tau_list, weak_design
from wfsel.metrics import restricted_eigen

RESULTS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")

CASES = ["spring_mass_damper", "simple_pendulum", "pendulum_drag",
         "driven_duffing", "hopf"]

if __name__ == "__main__":
    rows = []
    for name in CASES:
        sysd = SYSTEMS_BY_NAME[name]
        for sig in (0.0, 1e-2, 5e-2):
            for seed in range(3):
                d = simulate(sysd, seed=seed)
                X = add_noise(d["X"], sig, seed=seed)
                order = 2 if sysd.second_order else 1
                for use_deriv in (True, False):
                    spec = dict(sysd.lib, omega=sysd.omega)
                    spec["deriv"] = use_deriv and sysd.lib.get("deriv", False)
                    feats = build_library(spec, X.shape[1])
                    names = [f.name for f in feats]
                    tau_list = default_tau_list(sysd.T, L=3)
                    A, b, S, _ = weak_design(feats, d["t"], X, 0, order,
                                             tau_list)
                    # truth restricted to terms representable in this lib
                    truth = {k: v for k, v in sysd.truth[0].items()
                             if k in names}
                    re = restricted_eigen(A, names, truth)
                    rows.append(dict(system=name, sigma=sig, seed=seed,
                                     deriv_cols=use_deriv, P=len(names),
                                     **re))
                    print(rows[-1], flush=True)
    with open(os.path.join(RESULTS, "kappa.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("DONE kappa", flush=True)
