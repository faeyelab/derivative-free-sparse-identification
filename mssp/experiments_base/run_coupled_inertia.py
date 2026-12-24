"""a coupled two-degree-of-freedom system with admissible, nonconstant
inertia.

Momentum form  d/dt[ M(q) q' ] = F(q),  q = (x, y), with
    M(q) = I + a * Hess(x^2 y / 2) = [[1 + a y, a x], [a x, 1]],
whose rows are the gradients of x + a x y and y + a x^2 / 2. By the membership
test both equations lie in D:
    x'' = -a D_t^2(x y)     - (k1 + c) x + c y - d x'
    y'' = -a D_t^2(x^2 / 2) + c x - (k2 + c) y
Both positions are observed (velocities are not). The library holds
poly((x, y), 3), the k=1 atoms x', y' and five k=2 atoms D_t^2 of
{x^2/2, x y, y^2/2, x^2 y/2, x y^2/2} (P = 17). Methods share the design:
the primary pipeline with and without the k=2 atoms, a thresholded EBIC path
and MSTLS-WENDy, the last two with the same pruning. For the primary pipeline
we also record OLS and corrected-LS coefficients and intervals (true and
selected support) for the coverage of the true coefficients."""
import json, os, time
import numpy as np
from scipy.integrate import solve_ivp
import _paths  # noqa: F401
from baselib import (fit_deployed, corrected_ls_multi, inference_design, mstls,
                   wendy_fit, CovEngine)
from wfsel.library import Feature, _poly_features
from wfsel.weakform import weak_design, default_tau_list
from wfsel.model import _column_normalize, _t_backward, _practical_filter
from wfsel.baselines import ebic_path_refine
from wfsel.metrics import eval_equation
from wfsel.refine import _ols
from wfsel.systems import add_noise

A_IN, K1, K2, C, D = 0.5, 3.0, 2.0, 1.0, 0.2
T, DT = 20.0, 0.01
X0 = np.array([0.8, -0.5, 0.0, 0.0])
TRUTH = [{"D2[x y]": -A_IN, "x": -(K1 + C), "y": C, "x'": -D},
         {"D2[x^2/2]": -A_IN, "x": C, "y": -(K2 + C)}]
OPTS = {"ebic_refine": False, "bootstrap": False}
SIGMAS = (0.0, 1e-3, 1e-2, 5e-2)
NSEED = int(os.environ.get("R2_NSEED", "50"))
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"coupled_inertia_s{SHARD}.jsonl")


def rhs(_, s):
    x, y, vx, vy = s
    M = np.array([[1 + A_IN * y, A_IN * x], [A_IN * x, 1.0]])
    F = np.array([-(K1 + C) * x + C * y - D * vx, C * x - (K2 + C) * y])
    Mdot_qdot = A_IN * np.array([2 * vx * vy, vx * vx])
    acc = np.linalg.solve(M, F - Mdot_qdot)
    return [vx, vy, acc[0], acc[1]]


def simulate(seed):
    rng = np.random.default_rng(seed)
    x0 = X0 * (1.0 + 0.05 * rng.standard_normal(4))
    t = np.linspace(0.0, T, int(round(T / DT)) + 1)
    sol = solve_ivp(rhs, (0, T), x0, t_eval=t, rtol=1e-10, atol=1e-12)
    S = sol.y.T
    det = (1 + A_IN * S[:, 1]) - (A_IN * S[:, 0]) ** 2
    assert det.min() > 0.05, "inertia matrix lost positive definiteness"
    return t, S[:, :2]


def library(with_k2=True):
    feats = _poly_features(2, 3)
    feats.append(Feature("x'", "deriv", lambda X: np.ones(X.shape[0]), G=lambda X: X[:, 0]))
    feats.append(Feature("y'", "deriv", lambda X: np.ones(X.shape[0]), G=lambda X: X[:, 1]))
    if with_k2:
        for nm, G in (("D2[x^2/2]", lambda X: 0.5 * X[:, 0] ** 2),
                      ("D2[x y]", lambda X: X[:, 0] * X[:, 1]),
                      ("D2[y^2/2]", lambda X: 0.5 * X[:, 1] ** 2),
                      ("D2[x^2 y/2]", lambda X: 0.5 * X[:, 0] ** 2 * X[:, 1]),
                      ("D2[x y^2/2]", lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2)):
            feats.append(Feature(nm, "totdev", G, G=G, order=2))
    return feats


def design(feats, t, X, e, sig_c):
    tau_list = default_tau_list(T)
    A0, b, _, _ = weak_design(feats, t, X, target_channel=e, target_order=2,
                              tau_list=tau_list, p=4)
    des = dict(A_raw=A0, b=b, feats=feats, names=[f.name for f in feats],
               tau_list=tau_list, order=2, p=4)
    des["A"] = inference_design(des, t, X, sig_c) if max(sig_c) > 0 else A0
    return des


def refine(An, b, S):
    if S.any():
        S = _t_backward(An, b, S, t_min=2.5)
    if S.any():
        S = _practical_filter(An, b, S, rel_tol=1e-4)
    xi = np.zeros(An.shape[1])
    if S.any():
        xi[S] = _ols(An[:, S], b)
    return S, xi


def one(sig, seed):
    t, Xc = simulate(seed)
    X = add_noise(Xc, sig, seed)
    sig_c = [sig * Xc[:, c].std() for c in range(2)]
    rows = []
    for e in range(2):
        truth = TRUTH[e]
        des = design(library(True), t, X, e, sig_c)
        names = des["names"]
        A, b = des["A"], des["b"]
        An, scale = _column_normalize(A)
        out = {}
        fit = fit_deployed(A, b, 7000 + seed + 101 * e, OPTS)
        out["WFS"] = (fit["support"], fit["coef"])
        keep = np.array([not n.startswith("D2[") for n in names])
        fit2 = fit_deployed(A[:, keep], b, 7000 + seed + 101 * e, OPTS)
        c2 = np.zeros(len(names)); c2[keep] = fit2["coef"]
        s2 = np.zeros(len(names), dtype=bool); s2[keep] = fit2["support"]
        out["WFS, no k=2"] = (s2, c2)
        xi = ebic_path_refine(An, b, gamma=1.0)
        S, xi = refine(An, b, xi != 0)
        out["STLSQ-EBIC"] = (S, xi / scale)
        eng = CovEngine(des, t, X, e, sig_c) if sig > 0 else None
        w = mstls(A, b, fit=(lambda S_, eng=eng: wendy_fit(A, b, S_, eng)))
        S, xi = refine(An, b, w != 0)
        out["MSTLS-WENDy"] = (S, xi / scale)
        for meth, (S, coef) in out.items():
            m = eval_equation(names, S, coef, truth)
            rows.append(dict(system="coupled_inertia", method=meth, sigma=sig, seed=seed,
                             eq=e, **m, pred={n: float(c) for n, c, s in zip(names, coef, S) if s}))
        # intervals of the primary pipeline (true and selected support)
        if sig > 0:
            tidx = np.array([names.index(k) for k in truth])
            So = np.zeros(len(names), dtype=bool); So[tidx] = True
            (xs, ss), = corrected_ls_multi(des, t, X, e, [A], b, fit["support"], [sig_c])
            (xo, so), = corrected_ls_multi(des, t, X, e, [A], b, So, [sig_c])
            rows.append(dict(system="coupled_inertia", method="coverage", sigma=sig, seed=seed,
                             eq=e, terms=list(truth), truth=[truth[k] for k in truth],
                             sel=fit["support"][tidx].astype(int).tolist(),
                             cls=[[float(xs[j]), float(ss[j])] for j in tidx],
                             oracle_cls=[[float(xo[j]), float(so[j])] for j in tidx],
                             ols=[float(fit["coef"][j]) for j in tidx]))
    return rows


if __name__ == "__main__":
    tasks = [(sg, sd) for sg in SIGMAS for sd in range(NSEED)][SHARD::NSHARD]
    t0 = time.time()
    with open(OUT, "a") as f:
        for i, (sg, sd) in enumerate(tasks):
            try:
                for row in one(sg, sd):
                    f.write(json.dumps(row) + "\n")
            except Exception as ex:
                f.write(json.dumps({"sigma": sg, "seed": sd, "error": repr(ex)[:300]}) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    print("DONE", time.time() - t0)
