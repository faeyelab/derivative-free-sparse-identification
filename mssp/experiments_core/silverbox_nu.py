"""Silverbox sensitivity: CWS with the noise scale set to the pilot residual variance instead of
max(restricted noise variance, residual variance). The fourth-difference noise estimate is
inflated by signal at this sampling ratio (excitation up to about 200 Hz at 610 Hz), so the
default nu-hat is dominated by it. Same half-widths as the main run.
Output: results_core/silverbox_nu.json"""
import json
import os
import numpy as np
import silverbox as SB
from silverbox import (weak_design, fit_deployed, OPTS, _column_normalize, _ols, L0Objective,
                       rho_required, bnb, default_order, _t_backward, _practical_filter, NAMES,
                       rmse_mv)


def main():
    d = SB.load()
    y, u, tr = d["y"], d["u"], d["train"]
    W = tuple(json.load(open(SB.OUT))["choice"]["CWS"])
    A, b, Ws = weak_design(y[tr], u[tr], W)
    r = fit_deployed(A, b, 0, OPTS)
    pilot = r["support"] if r["support"].any() else r["map_support"]
    An, sc = _column_normalize(A)
    P = An.shape[1]
    rp = b - An[:, pilot] @ _ols(An[:, pilot], b)
    nu = float(rp @ rp) / (len(b) - int(pilot.sum()))
    obj = L0Objective(An, b, nu, 2.0 * rho_required(P, 8, 0.1))
    rb = bnb(obj, k=8, kappa0=1e-3, m=3, order=default_order(An, b),
             incumbents=[list(np.where(pilot)[0])], time_limit=300)
    S = np.zeros(P, bool)
    S[rb["top"][0][1]] = True
    S_np = S.copy()
    S = _t_backward(An, b, S, t_min=2.5)
    S = _practical_filter(An, b, S, rel_tol=1e-4)
    out = {"nu": nu, "widths": list(W), "finished": bool(rb["finished"])}
    for lab, SS in (("before pruning", S_np), ("after pruning", S)):
        c = np.zeros(P)
        c[SS] = _ols(An[:, SS], b) / sc[SS]
        out[lab] = dict(terms=[n for n, g in zip(NAMES, SS) if g], n_terms=int(SS.sum()),
                        **{sp: rmse_mv(c, y[d[sp]], u[d[sp]]) for sp in ("test_ms", "arrow_noex", "arrow")})
        print(lab, out[lab], flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(SB.OUT), "silverbox_nu.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
