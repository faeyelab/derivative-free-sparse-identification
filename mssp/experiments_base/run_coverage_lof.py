"""lack-of-fit (dispersion) scaling of the corrected-LS intervals.

Re-runs the selections of run_coverage_base.py (same seeds, so the same supports)
and, for the selected support, the temporal split and the true support,
computes the corrected-LS estimate, its first-order sandwich covariance, and
the dispersion ratio

    phi = ||b - A_S xi~||^2 / tr(M C_R M^T),   M = I - A_S Q~^{-1} A_S^T,

the observed residual energy over the energy the first-order noise model
predicts. phi > 1 signals misfit the noise model does not explain (a missed or
substituted term after selection, quadrature error). The scaled interval uses
se * sqrt(max(1, phi)), the quasi-likelihood dispersion correction."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import (make_data, deployed_design, fit_deployed, temporal_halves,
                   _design_noise_factors)
from wfsel.systems import ALL_SYSTEMS

OPTS = {"ebic_refine": False, "bootstrap": False}
NREP = int(os.environ.get("BASE_NREP", "50"))
SIGMAS = (1e-2, 5e-2)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"coverage_lof_s{SHARD}.jsonl")


def cls_lof(design, t, X, e, A, b, support, sigmas, rows=None, weights=None):
    """(xi, se, phi) of corrected LS on a support."""
    P = A.shape[1]
    xi, se = np.zeros(P), np.full(P, np.nan)
    idx, Bc, Dc = _design_noise_factors(design, t, X, e, support, weights)
    if idx.size == 0:
        return xi, se, np.nan
    if rows is not None:
        Bc = [Bm[rows] for Bm in Bc]
        Dc = {j: [Dm[rows] for Dm in Dc[j]] for j in idx}
        A, b = A[rows], b[rows]
    As = A[:, idx]
    k, nc = idx.size, len(Bc)
    s2 = np.array(sigmas) ** 2
    Tm, tv = np.zeros((k, k)), np.zeros(k)
    for c in range(nc):
        for a, ja in enumerate(idx):
            tv[a] += s2[c] * float(np.sum(Dc[ja][c] * Bc[c]))
            for bb, jb in enumerate(idx):
                Tm[a, bb] += s2[c] * float(np.sum(Dc[ja][c] * Dc[jb][c]))
    Qt = As.T @ As - Tm
    try:
        beta = np.linalg.solve(Qt, As.T @ b - tv)
        Qi = np.linalg.inv(Qt)
    except np.linalg.LinAlgError:
        return xi, se, np.nan
    xi[idx] = beta
    C = np.zeros((As.shape[0], As.shape[0]))
    for c in range(nc):
        R = Bc[c].copy()
        for a, j in enumerate(idx):
            R -= beta[a] * Dc[j][c]
        C += s2[c] * (R @ R.T)
    cov = Qi @ As.T @ C @ As @ Qi
    se[idx] = np.sqrt(np.maximum(np.diag(cov), 0.0))
    Mm = np.eye(As.shape[0]) - As @ Qi @ As.T
    res = b - As @ beta
    expct = float(np.trace(Mm @ C @ Mm.T))
    phi = float(res @ res) / expct if expct > 0 else np.nan
    return xi, se, phi


def one(name, sig, rep):
    sysd, t, X, _ = make_data(name, sig, 20000 + rep)
    nq = 1 if sysd.second_order else X.shape[1]
    sig_or = [sig * X[:, c].std() for c in range(X.shape[1])]
    out = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        truth = sysd.truth[e]
        tidx = np.array([names.index(k) for k in truth])
        seed = 20000 + rep + 101 * e
        S = fit_deployed(A, b, seed, OPTS)["support"]
        rec = {"system": name, "sigma": sig, "rep": rep, "eq": e,
               "sel_check": S[tidx].astype(int).tolist()}
        x, s, ph = cls_lof(des, t, X, e, A, b, S, sig_or)
        rec["cls_lof"] = [[float(x[j]), float(s[j] * np.sqrt(max(1.0, ph)) if np.isfinite(ph) else s[j])] for j in tidx]
        rec["phi_sel"] = ph
        first, second = temporal_halves(t, des["tau_list"])
        S2 = fit_deployed(A, b, seed + 3, OPTS, rows=first)["support"]
        x, s, ph = cls_lof(des, t, X, e, A, b, S2, sig_or, rows=second)
        rec["tsplit_lof"] = [[float(x[j]), float(s[j] * np.sqrt(max(1.0, ph)) if np.isfinite(ph) else s[j])] for j in tidx]
        rec["phi_tsplit"] = ph
        So = np.zeros(len(names), dtype=bool)
        So[tidx] = True
        x, s, ph = cls_lof(des, t, X, e, A, b, So, sig_or)
        rec["oracle_lof"] = [[float(x[j]), float(s[j] * np.sqrt(max(1.0, ph)) if np.isfinite(ph) else s[j])] for j in tidx]
        rec["phi_oracle"] = ph
        out.append(rec)
    return out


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
