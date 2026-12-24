"""the whole pipeline with the estimated noise level.

In the calibration study the estimated-noise CLS intervals reuse the supports
selected by the deployed pipeline, whose column debiasing uses the true relative
noise level. Here the noise level is estimated from the record and used
throughout: channel-specific column debiasing for selection, then corrected
least squares with the same estimates for inference. Same systems, noise levels,
replicates and seeds as run_coverage_base.py, so the deployed selection is
reproduced exactly and compared fit by fit."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import (make_data, deployed_design, fit_deployed, corrected_ls_multi,
                   sigma_hat, inference_design)
from wfsel.metrics import eval_equation
from wfsel.systems import ALL_SYSTEMS

OPTS = {"ebic_refine": False, "bootstrap": False}
NREP = int(os.environ.get("BASE_NREP", "50"))
SIGMAS = (1e-2, 5e-2)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"estsigma_e2e_s{SHARD}.jsonl")


def one(name, sig, rep):
    sysd, t, X, _ = make_data(name, sig, 20000 + rep)
    nq = 1 if sysd.second_order else X.shape[1]
    sig_es = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)          # deployed (true relative sigma)
        names = des["names"]
        truth = sysd.truth[e]
        tidx = np.array([names.index(k) for k in truth])
        seed = 20000 + rep + 101 * e                       # same seed as the coverage study
        S_dep = fit_deployed(des["A"], des["b"], seed, OPTS)["support"]
        A_es = inference_design(des, t, X, sig_es)         # sigma-hat, channel-specific
        fit = fit_deployed(A_es, des["b"], seed, OPTS)
        S = fit["support"]
        (xc, sc), = corrected_ls_multi(des, t, X, e, [A_es], des["b"], S, [sig_es])
        rows.append({
            "system": name, "sigma": sig, "rep": rep, "eq": e,
            "e2e_sel": S[tidx].astype(int).tolist(),
            "e2e_cls": [[float(xc[j]), float(sc[j])] for j in tidx],
            "same_support": int(np.array_equal(S, S_dep)),
            "f1_dep": eval_equation(names, S_dep, np.ones(len(names)), truth)["f1"],
            "f1_e2e": eval_equation(names, S, fit["coef"], truth)["f1"],
            "sigma_ratio": [float(a / (sig * X[:, c].std())) for c, a in enumerate(sig_es)]})
    return rows


if __name__ == "__main__":
    tasks = [(s.name, sg, rp) for s in ALL_SYSTEMS for sg in SIGMAS
             for rp in range(NREP)][SHARD::NSHARD]
    t0 = time.time()
    with open(OUT, "a") as f:
        for i, (name, sg, rp) in enumerate(tasks):
            try:
                for row in one(name, sg, rp):
                    f.write(json.dumps(row) + "\n")
            except Exception as ex:
                f.write(json.dumps({"system": name, "sigma": sg, "rep": rp,
                                    "error": repr(ex)[:300]}) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
