"""SINDy-PI with a derivative-containing implicit library.

For the seven systems with second-order targets (second-order group, driven
Duffing, conservation-law group) the implicit library is
    {s(x) * m : s in the group's state functions, m in {1, xdot, xdot^2, xddot}}
(+ forcing terms for Duffing), so every true relation, including the
conservation-law form eta(x) xddot + eta'(x) xdot^2 = F(x), is sparse in it.
Derivatives come from Savitzky-Golay filters, as for the other strong-form
baselines. Candidate left-hand sides are the columns containing xddot; each is
regressed on the others by thresholded least squares with the EBIC-selected
threshold, and the pivot with the smallest normalized residual plus 1e-3 per
term is kept (the selection rule of our SINDy-PI baseline). The relation is
scored by support F1 on implicit monomials, the same basis in which WFS's
explicit model is expanded in the analysis script."""
import json, os, time
import numpy as np
import _paths  # noqa: F401
from baselib import make_data
from wfsel.systems import ALL_SYSTEMS
from wfsel.weakform import estimate_derivative, smooth_states
from wfsel.baselines import stlsq_bic

SIGMAS = [0.0, 1e-3, 1e-2, 5e-2]
SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join(_paths.OUT, "sindypi_implicit.jsonl")


def base_functions(sysd):
    deg = sysd.lib.get("poly_deg", 3)
    fs = [(("x^%d" % k) if k > 1 else ("x" if k == 1 else "1"),
           (lambda x, k=k: x ** k)) for k in range(deg + 1)]
    if sysd.lib.get("trig_x", False):
        fs += [("sin(x)", np.sin), ("cos(x)", np.cos)]
    return fs


def run(sysd, sig, seed):
    _, t, X, _ = make_data(sysd.name, sig, seed)
    dt = t[1] - t[0]
    xs = smooth_states(X, dt, sig)[:, 0]
    xd = estimate_derivative(X[:, 0], dt, sig, order=1)
    xdd = estimate_derivative(X[:, 0], dt, sig, order=2)
    m = max(5, int(0.02 * t.size))
    sl = slice(m, -m)
    mult = {"1": np.ones_like(xs), "xd": xd, "xd^2": xd ** 2, "xdd": xdd}
    cols, keys = [], []
    for bn, bf in base_functions(sysd):
        for mn, mv in mult.items():
            cols.append((bf(xs) * mv)[sl])
            keys.append((bn, mn))
    if sysd.lib.get("forcing", False):
        for nm, fn in (("sin(wt)", np.sin), ("cos(wt)", np.cos)):
            cols.append(fn(sysd.omega * t)[sl])
            keys.append((nm, "1"))
    Th = np.column_stack(cols)
    cs = np.linalg.norm(Th, axis=0)
    cs[cs < 1e-300] = 1.0
    Tn = Th / cs
    out = []
    for meth, pivots in (("SINDy-PI-implicit", [p for p, k in enumerate(keys) if k[1] == "xdd"]),
                         ("SINDy-implicit-rhs", [keys.index(("1", "xdd"))])):
        out.append(_fit(sysd, sig, seed, meth, pivots, keys, Tn, cs))
    return out


def _fit(sysd, sig, seed, meth, pivots, keys, Tn, cs):
    t0 = time.perf_counter()
    best, best_res = None, np.inf
    for p in pivots:
        keep = [k for k in range(len(keys)) if k != p]
        c = stlsq_bic(Tn[:, keep], Tn[:, p])
        r = Tn[:, p] - Tn[:, keep] @ c
        res = float(r @ r) + 1e-3 * (np.count_nonzero(c) + 1)
        if res < best_res:
            coef = np.zeros(len(keys))
            coef[p] = 1.0
            coef[keep] = -c
            best_res, best = res, coef / cs
    supp = ["%s|%s" % k for k, v in zip(keys, best) if abs(v) > 0]
    return dict(system=sysd.name, group=sysd.group, method=meth,
                sigma=sig, seed=seed, eq=0, runtime=time.perf_counter() - t0,
                support=supp, relation={"%s|%s" % k: float(v) for k, v in zip(keys, best) if v})


if __name__ == "__main__":
    with open(OUT, "w") as f:
        for sysd in ALL_SYSTEMS:
            if not sysd.second_order:
                continue
            for sig in SIGMAS:
                for seed in SEEDS:
                    for row in run(sysd, sig, seed):
                        f.write(json.dumps(row) + "\n")
            print(sysd.name, flush=True)
