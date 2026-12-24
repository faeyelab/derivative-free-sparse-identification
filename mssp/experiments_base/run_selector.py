"""selector-only comparison on the identical design.

Dictionary, multiscale weak form (L=3), O(sigma^2) design debiasing, refinement
stages (iii)-(iv) and noise level are held fixed; only the support selector
changes. The Gibbs-MAP and EBIC+bootstrap selectors are read from the ablation
grid of the base study (same code, design and seeds); the others run here."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import make_data, deployed_design, mstls, wendy_fit, CovEngine
from wfsel.model import _column_normalize, _t_backward, _practical_filter
from wfsel.baselines import ebic_path_refine
from wfsel.metrics import eval_equation
from wfsel.systems import ALL_SYSTEMS
from wfsel.refine import _ols

SIGMAS = [0.0, 1e-3, 1e-2, 5e-2]
SEEDS = [0, 1, 2, 3, 4]
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, "selector.jsonl" if NSHARD == 1 else f"selector_s{SHARD}.jsonl")


def refine(An, b, S):
    """Stages (iii)-(iv) of the deployed pipeline on a normalized design."""
    if S.any():
        S = _t_backward(An, b, S, t_min=2.5)
    if S.any():
        S = _practical_filter(An, b, S, rel_tol=1e-4)
    xi = np.zeros(An.shape[1])
    if S.any():
        xi[S] = _ols(An[:, S], b)
    return S, xi


def run(name, sig, seed):
    sysd, t, X, _ = make_data(name, sig, seed)
    nq = 1 if sysd.second_order else X.shape[1]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        An, scale = _column_normalize(A)
        sig_c = [sig * X[:, c].std() for c in range(X.shape[1])]
        out = {}
        t0 = time.perf_counter()
        xi = ebic_path_refine(An, b, gamma=1.0)
        S, xi = refine(An, b, xi != 0)
        out["STLSQ-EBIC"] = (S, xi / scale, time.perf_counter() - t0)
        t0 = time.perf_counter()
        w = mstls(A, b)
        out["MSTLS"] = (w != 0, w, time.perf_counter() - t0)
        t1 = time.perf_counter()
        S, xi = refine(An, b, w != 0)
        out["MSTLS+refine"] = (S, xi / scale, out["MSTLS"][2] + time.perf_counter() - t1)
        t0 = time.perf_counter()
        eng = CovEngine(des, t, X, e, sig_c) if sig > 0 else None
        w = mstls(A, b, fit=(lambda S, eng=eng: wendy_fit(A, b, S, eng)))
        out["MSTLS-WENDy"] = (w != 0, w, time.perf_counter() - t0)
        t1 = time.perf_counter()
        S, xi = refine(An, b, w != 0)
        out["MSTLS-WENDy+refine"] = (S, xi / scale, out["MSTLS-WENDy"][2] + time.perf_counter() - t1)
        for meth, (S, coef, rt) in out.items():
            m = eval_equation(names, S, coef, sysd.truth[e])
            rows.append(dict(system=name, group=sysd.group, method=meth, sigma=sig,
                             seed=seed, eq=e, runtime=rt, **m,
                             pred={n: float(c) for n, c, s in zip(names, coef, S) if s}))
    return rows


if __name__ == "__main__":
    done = set()
    import glob
    for fn in glob.glob(os.path.join(_paths.OUT, "selector*.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["system"], r["sigma"], r["seed"]))
    tasks = [(s, sig, seed) for s in ALL_SYSTEMS for sig in SIGMAS for seed in SEEDS]
    tasks = tasks[SHARD::NSHARD]
    t0 = time.time()
    with open(OUT, "a") as f:
        for s, sig, seed in tasks:
                    if (s.name, sig, seed) in done:
                        continue
                    try:
                        for row in run(s.name, sig, seed):
                            f.write(json.dumps(row) + "\n")
                    except Exception as ex:
                        f.write(json.dumps({"system": s.name, "sigma": sig, "seed": seed,
                                            "error": repr(ex)[:300]}) + "\n")
                    f.flush()
                    print(s.name, sig, seed, "%.0fs" % (time.time() - t0), flush=True)
