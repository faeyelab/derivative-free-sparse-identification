"""temporal split on the raw samples.

the row split built one design from the whole record and then chose rows by
window position. Its debiasing used full-record standard deviations, its gate
used full-record column norms, and the estimated noise level used the whole
record, so inference-half samples could influence selection preprocessing.

Here the raw samples are split at the midpoint first. Each half gets its own
weak-form design, debiasing, gate and noise estimate, computed from that half
alone. Selection runs on the first half; corrected least squares on the second.
With independent noise the selected support is then independent of the
inference-half noise. The known-noise variant uses the generating noise level
sigma * std(clean channel), a constant of the experiment.

Same systems, noise levels, replicates and seeds as run_coverage_base.py; output
is merged into the coverage records by key (system, sigma, rep, eq)."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import (make_data, deployed_design, fit_deployed, corrected_ls_multi,
                   sigma_hat, inference_design)
from wfsel.systems import ALL_SYSTEMS

OPTS = {"ebic_refine": False, "bootstrap": False}
NREP = int(os.environ.get("BASE_NREP", "50"))
SIGMAS = (1e-2, 5e-2)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"tsplit_raw_s{SHARD}.jsonl")


def one(name, sig, rep):
    sysd, t, X, Xc = make_data(name, sig, 20000 + rep)
    nq = 1 if sysd.second_order else X.shape[1]
    h = t.size // 2
    t1, X1 = t[:h], X[:h]                 # selection half
    t2, X2 = t[h:], X[h:]                 # inference half (disjoint samples)
    sig_true = [sig * Xc[:, c].std() for c in range(X.shape[1])]
    sig_est2 = [sigma_hat(X2[:, c]) for c in range(X.shape[1])]
    rows = []
    for e in range(nq):
        truth = sysd.truth[e]
        seed = 20000 + rep + 101 * e
        des1 = deployed_design(sysd, t1, X1, e, sig)      # first-half preprocessing only
        names = des1["names"]
        tidx = np.array([names.index(k) for k in truth])
        S = fit_deployed(des1["A"], des1["b"], seed + 3, OPTS)["support"]
        des2 = deployed_design(sysd, t2, X2, e, sig)      # second-half design
        A_inf = [inference_design(des2, t2, X2, s_) for s_ in (sig_true, sig_est2)]
        ct = corrected_ls_multi(des2, t2, X2, e, A_inf, des2["b"], S,
                                [sig_true, sig_est2], with_phi=True)
        lof = lambda tr: (tr[0], tr[1] * np.sqrt(max(1.0, tr[2])) if np.isfinite(tr[2]) else tr[1])
        rec = {"system": name, "sigma": sig, "rep": rep, "eq": e,
               "tsplit_sel": S[tidx].astype(int).tolist(),
               "tsplit_rows": [int(des1["A"].shape[0]), int(des2["A"].shape[0])],
               "phi_tsplit": ct[0][2]}
        for key, tr in (("tsplit", ct[0][:2]), ("tsplit_lof", lof(ct[0])),
                        ("tsplit_est", ct[1][:2]), ("tsplit_est_lof", lof(ct[1]))):
            rec[key] = [[float(tr[0][j]), float(tr[1][j])] for j in tidx]
        rows.append(rec)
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
