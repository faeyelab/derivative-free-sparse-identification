"""does corrected least squares change coefficient accuracy?

For every system, noise level and seed, the primary pipeline selects a support;
on that support we compare three estimators of the coefficients:
  ols      the OLS refit the pipeline reports
  cls      corrected least squares, generating noise level, channel-specific
           inference design
  cls_est  corrected least squares with the noise level estimated from the data
Errors: relative error on the true support and over the full vector."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import (make_data, deployed_design, fit_deployed, corrected_ls_multi,
                   sigma_hat, inference_design)
from wfsel.systems import ALL_SYSTEMS

OPTS = {"ebic_refine": False, "bootstrap": False}
SIGMAS = (1e-3, 1e-2, 5e-2)
SEEDS = range(int(os.environ.get("R2_NSEED", "10")))
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"estimator_cmp_s{SHARD}.jsonl")


def errors(coef, names, truth):
    tv = np.array([truth.get(n, 0.0) for n in names])
    ts = np.array([n in truth for n in names])
    nt = np.linalg.norm(tv[ts])
    return (float(np.linalg.norm(coef[ts] - tv[ts]) / nt),
            float(np.linalg.norm(coef - tv) / nt))


def one(name, sig, seed):
    sysd, t, X, Xc = make_data(name, sig, seed)
    nq = 1 if sysd.second_order else X.shape[1]
    sig_true = [sig * Xc[:, c].std() for c in range(X.shape[1])]
    sig_est = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        names = des["names"]
        fit = fit_deployed(des["A"], des["b"], seed + 101 * e, OPTS)
        S = fit["support"]
        rec = {"system": name, "group": sysd.group, "sigma": sig, "seed": seed, "eq": e,
               "n_sel": int(S.sum()),
               "exact": int(set(np.array(names)[S]) == set(sysd.truth[e]))}
        A_inf = [inference_design(des, t, X, s_) for s_ in (sig_true, sig_est)]
        cl = corrected_ls_multi(des, t, X, e, A_inf, des["b"], S, [sig_true, sig_est])
        for key, coef in (("ols", fit["coef"]), ("cls", cl[0][0]), ("cls_est", cl[1][0])):
            ts, fv = errors(np.asarray(coef, dtype=float), names, sysd.truth[e])
            rec[key + "_ts"], rec[key + "_fv"] = ts, fv
        rows.append(rec)
    return rows


if __name__ == "__main__":
    tasks = [(s.name, sg, sd) for s in ALL_SYSTEMS for sg in SIGMAS
             for sd in SEEDS][SHARD::NSHARD]
    t0 = time.time()
    with open(OUT, "a") as f:
        for i, (name, sg, sd) in enumerate(tasks):
            try:
                for row in one(name, sg, sd):
                    f.write(json.dumps(row) + "\n")
            except Exception as ex:
                f.write(json.dumps({"system": name, "sigma": sg, "seed": sd,
                                    "error": repr(ex)[:300]}) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
