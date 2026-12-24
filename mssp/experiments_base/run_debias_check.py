"""does the selection-stage design debiasing need channel-specific noise?

The deployed design subtracts the O(sigma^2) column bias
1/2 sigma^2 W_k sum_c d^2 g / dx_c^2 with the TARGET channel's noise level for
every channel. The correct first-order bias is 1/2 sum_c sigma_c^2 W_k
d^2 g / dx_c^2. For every multichannel system we fit the primary configuration
(MAP + pruning) on three designs (deployed, channel-specific, no debiasing)
and record the selected supports and F1."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import make_data, deployed_design, fit_deployed, _partials
from wfsel.weakform import bump_windows, weak_design, default_tau_list
from wfsel.model import DEFAULTS
from wfsel.metrics import eval_equation
from wfsel.systems import ALL_SYSTEMS
from baselib import library

OPTS = {"ebic_refine": False, "bootstrap": False}
SIGMAS = (1e-3, 1e-2, 5e-2)
SEEDS = range(5)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"debias_check_s{SHARD}.jsonl")


def channel_bias(feats, t, X, tau_list, sig_c, p=4):
    dt = t[1] - t[0]
    blocks = []
    for tau in tau_list:
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=p)
        nrm = 1.0 / np.sqrt(tau)
        cols = []
        for ft in feats:
            if ft.kind == "forcing":
                cols.append(np.zeros(Psi.shape[0]))
                continue
            W = {"state": Psi, "deriv": -dPsi}.get(ft.kind)
            if ft.kind == "totdev":
                W = ddPsi if ft.order == 2 else -dPsi
            _, d2 = _partials(ft, X)
            g2 = sum(0.5 * s ** 2 * d for s, d in zip(sig_c, d2))
            cols.append((W @ g2) * dt * nrm)
        blocks.append(np.stack(cols, axis=1))
    return np.vstack(blocks)


def main():
    tasks = [(s.name, sg, sd) for s in ALL_SYSTEMS if not s.second_order
             for sg in SIGMAS for sd in SEEDS][SHARD::NSHARD]
    with open(OUT, "a") as f:
        for name, sg, sd in tasks:
            sysd, t, X, _ = make_data(name, sg, sd)
            sig_c = [sg * X[:, c].std() for c in range(X.shape[1])]
            for e in range(X.shape[1]):
                des = deployed_design(sysd, t, X, e, sg)
                feats = des["feats"]
                A0, b, _, _ = weak_design(feats, t, X, target_channel=e, target_order=1,
                                          tau_list=des["tau_list"], p=DEFAULTS["p"])
                Bc = channel_bias(feats, t, X, des["tau_list"], sig_c, p=DEFAULTS["p"])
                ok = np.linalg.norm(Bc, axis=0) <= 0.05 * np.maximum(np.linalg.norm(A0, axis=0), 1e-300)
                designs = {"deployed": des["A"], "channel": A0 - Bc * ok[None, :], "none": A0}
                rec = dict(system=name, sigma=sg, seed=sd, eq=e)
                for k, A in designs.items():
                    t0 = time.perf_counter()
                    r = fit_deployed(A, b, 1000 * sd + 101 * e, OPTS)
                    S = r["support"]
                    rec[k + "_S"] = np.where(S)[0].tolist()
                    rec[k + "_f1"] = eval_equation(des["names"], S, r["coef"], sysd.truth[e])["f1"]
                    rec[k + "_t"] = time.perf_counter() - t0
                rec["n_debiased_deployed"] = int((np.abs(des["A"] - A0).sum(axis=0) > 0).sum())
                rec["n_debiased_channel"] = int(ok.sum() - (np.linalg.norm(Bc, axis=0) == 0)[ok].sum())
                f.write(json.dumps(rec) + "\n")
                f.flush()
    print("DONE")


if __name__ == "__main__":
    main()
