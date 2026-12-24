"""calibration study for the deployed configuration.

For every (system, sigma, replicate) and equation, record for each true term:
whether each selection selected it, and the estimate and standard error of each
interval construction, so that coverage can be read at any nominal level, per
system and per coefficient, with Monte-Carlo uncertainty.

Constructions
  post         posterior draws (PIT of the true value)
  ols          naive post-selection OLS (iid residual variance)
  eivdiag      the per-column EIV interval of the pilot pipeline (residual variance + sum xi_j^2 V_j V_j^T)
  eivfull_ols  OLS + complete first-order residual covariance
  cls          corrected least squares + complete covariance, oracle noise level
  cls_est      same with the noise level estimated from the data
  cls_half     same with the noise level halved (misspecified)
  cls_double   same with the noise level doubled (misspecified)
  rsplit       random row split: select on one half, cls on the other
  tsplit       temporal split: select on the first half of the record, cls on
               the second half (disjoint samples)
  oracle_cls   cls on the true support (no selection)
  oracle_ols   naive OLS on the true support
"""
import json, os, sys, time
import numpy as np
import _paths  # noqa: F401
from baselib import (make_data, deployed_design, fit_deployed, ols_cov,
                   full_residual_cov, corrected_ls_multi, eiv_diag_se,
                   sigma_hat, temporal_halves, inference_design)
from wfsel.systems import ALL_SYSTEMS

CONFIG = os.environ.get("BASE_CONFIG", "map")
OPTS = {"map": {"ebic_refine": False, "bootstrap": False},
        "full": {}}[CONFIG]
NREP = int(os.environ.get("BASE_NREP", "50"))
SIGMAS = (1e-2, 5e-2)
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"coverage_base_{CONFIG}_s{SHARD}{os.environ.get('BASE_TAG', '')}.jsonl")
# Corrected-LS variants use a design debiased with channel-specific
# noise levels for each noise-level variant, and record dispersion-scaled intervals.


def pit(draws, truth):
    return float(np.mean(draws < truth) + 0.5 * np.mean(draws == truth))


def one(name, sig, rep):
    sysd, t, X, Xc = make_data(name, sig, 20000 + rep)
    nq = 1 if sysd.second_order else X.shape[1]
    sig_or = [sig * X[:, c].std() for c in range(X.shape[1])]
    sig_es = [sigma_hat(X[:, c]) for c in range(X.shape[1])]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        truth = sysd.truth[e]
        tidx = np.array([names.index(k) for k in truth])
        tval = np.array([truth[k] for k in truth])
        seed = 20000 + rep + 101 * e
        t0 = time.perf_counter()
        fit = fit_deployed(A, b, seed, OPTS)
        S = fit["support"]
        rec = {"system": name, "group": sysd.group, "sigma": sig, "rep": rep,
               "eq": e, "config": CONFIG, "terms": list(truth),
               "truth": tval.tolist(), "sel": S[tidx].astype(int).tolist(),
               "n_sel": int(S.sum()), "exact": int(set(np.where(S)[0]) == set(tidx)),
               "runtime": time.perf_counter() - t0}
        draws = fit["draws"]
        rec["post_pit"] = [pit(draws[:, j], v) if draws.shape[0] else None
                           for j, v in zip(tidx, tval)]
        x0, s0 = ols_cov(A, b, S, None)
        C = full_residual_cov(des, t, X, e, x0, sig_or, S)
        x1, s1 = ols_cov(A, b, S, C)
        sd = eiv_diag_se(A, b, S, x0, des["pack"]) if des["pack"] else np.full(len(names), np.nan)
        # inference designs: channel-specific column debiasing for each noise level
        sets = [sig_or, sig_es, [0.5 * s for s in sig_or], [2 * s for s in sig_or]]
        A_inf = [inference_design(des, t, X, sg_) for sg_ in sets]
        cl = corrected_ls_multi(des, t, X, e, A_inf, b, S, sets, with_phi=True)
        lof = lambda tr: (tr[0], tr[1] * np.sqrt(max(1.0, tr[2])) if np.isfinite(tr[2]) else tr[1])
        for key, (xv, sv) in (("ols", (x0, s0)), ("eivdiag", (x0, sd)),
                              ("eivfull_ols", (x1, s1)), ("cls", cl[0][:2]),
                              ("cls_est", cl[1][:2]), ("cls_half", cl[2][:2]),
                              ("cls_double", cl[3][:2]), ("cls_lof", lof(cl[0])),
                              ("cls_est_lof", lof(cl[1]))):
            rec[key] = [[float(xv[j]), float(sv[j])] for j in tidx]
        rec["phi_sel"] = cl[0][2]
        # random row split, cls on the other half
        if os.environ.get("BASE_RSPLIT", "0") == "1":
          rng = np.random.default_rng(seed)
          perm = rng.permutation(A.shape[0])
          h1, h2 = np.sort(perm[: A.shape[0] // 2]), np.sort(perm[A.shape[0] // 2:])
          f1 = fit_deployed(A, b, seed + 2, OPTS, rows=h1)
          (xr, sr), = corrected_ls_multi(des, t, X, e, A, b, f1["support"], [sig_or], rows=h2)
          rec["rsplit_sel"] = f1["support"][tidx].astype(int).tolist()
          rec["rsplit"] = [[float(xr[j]), float(sr[j])] for j in tidx]
        # temporal split: disjoint samples for selection and inference
        first, second = temporal_halves(t, des["tau_list"])
        f2 = fit_deployed(A, b, seed + 3, OPTS, rows=first)
        ct = corrected_ls_multi(des, t, X, e, A_inf[:2], b, f2["support"], sets[:2],
                                rows=second, with_phi=True)
        rec["tsplit_sel"] = f2["support"][tidx].astype(int).tolist()
        for key, tr in (("tsplit", ct[0][:2]), ("tsplit_lof", lof(ct[0])),
                        ("tsplit_est", ct[1][:2]), ("tsplit_est_lof", lof(ct[1]))):
            rec[key] = [[float(tr[0][j]), float(tr[1][j])] for j in tidx]
        rec["phi_tsplit"] = ct[0][2]
        rec["tsplit_rows"] = [int(first.size), int(second.size)]
        # oracle support
        So = np.zeros(len(names), dtype=bool)
        So[tidx] = True
        co, = corrected_ls_multi(des, t, X, e, A_inf[:1], b, So, [sig_or], with_phi=True)
        xo, so = co[0], co[1]
        xn, sn = ols_cov(A, b, So, None)
        rec["oracle_cls"] = [[float(xo[j]), float(so[j])] for j in tidx]
        xl, sl = lof(co)
        rec["oracle_lof"] = [[float(xl[j]), float(sl[j])] for j in tidx]
        rec["phi_oracle"] = co[2]
        rec["oracle_ols"] = [[float(xn[j]), float(sn[j])] for j in tidx]
        rec["sigma_ratio"] = [float(a / bq) for a, bq in zip(sig_es, sig_or)]
        rows.append(rec)
    return rows


if __name__ == "__main__":
    tasks = [(s.name, sg, rp) for s in ALL_SYSTEMS for sg in SIGMAS
             for rp in range(NREP)]
    tasks = tasks[SHARD::NSHARD]
    done = set()
    import glob
    for fn in glob.glob(os.path.join(_paths.OUT, f"coverage_base_{CONFIG}_s*.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["system"], r["sigma"], r["rep"]))
    t0 = time.time()
    with open(OUT, "a") as f:
        for i, (name, sg, rp) in enumerate(tasks):
            if (name, sg, rp) in done:
                continue
            try:
                for row in one(name, sg, rp):
                    f.write(json.dumps(row) + "\n")
            except Exception as ex:   # record and continue
                f.write(json.dumps({"system": name, "sigma": sg, "rep": rp,
                                    "error": repr(ex)[:300]}) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
