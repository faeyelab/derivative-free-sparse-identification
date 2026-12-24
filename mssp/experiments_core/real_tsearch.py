"""Blind residual test on the measured Schmidt-Lipson records.

Same procedure as target_search.py: every function inside a D_t^2 atom of the record's
derivative-free library is used in turn as the target, fitted by exact best subset with at
most four terms, and RSS is compared with the scaled chi-square law of the propagated noise
at level 0.01. The weak designs of real_mech.py (trapezoid weights, gap windows dropped for
the double pendulum) are not built from closed-form test-function matrices, so the noise law
is obtained by Monte Carlo: white noise of the fourth-difference level sigma-hat_c is added
to the tracked positions, the residual of the fitted relation is recomputed with fixed
coefficients, projected off the fitted columns, and its mean and variance give g and h.
Records: double pendulum run 1 (curved, r = 0), coupled carts (flat, r = 2), pendulum
(one degree of freedom, r = 1). Output: results_core/real_tsearch.json"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
import _paths  # noqa: F401,E402
import real_mech as RM  # noqa: E402
from baselib import sigma_hat  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core", "real_tsearch.json")
NMC = 80
SMAX = 4
ALPHA = 0.01


def records():
    t, C = RM.load("real_double_pend_h_1.txt", 0.0)
    G = {"th1": lambda Y: Y[:, 0], "th2": lambda Y: Y[:, 1],
         "sin th1": lambda Y: np.sin(Y[:, 0]), "cos th1": lambda Y: np.cos(Y[:, 0]),
         "sin th2": lambda Y: np.sin(Y[:, 1]), "cos th2": lambda Y: np.cos(Y[:, 1]),
         "sin(th1-th2)": lambda Y: np.sin(Y[:, 0] - Y[:, 1]),
         "cos(th1-th2)": lambda Y: np.cos(Y[:, 0] - Y[:, 1])}
    lib = [(f"D2[{k}]", 2, f) for k, f in G.items()]
    lib += [("D1[th1]", 1, G["th1"]), ("D1[th2]", 1, G["th2"])]
    lib += [(k, 0, f) for k, f in G.items()] + [("1", 0, lambda Y: np.ones(Y.shape[0]))]
    yield "double pendulum (run 1)", t, C[:, :2], lib, dict(fracs=(0.01, 0.02), nogap=True), set()

    t, C = RM.load("real_double_linear_h_1.txt", 0.0)
    Y = C[:, :2]
    mu, sd = Y.mean(0), Y.std(0)
    std = lambda Y: (Y - mu) / sd
    pol = {}
    for i in range(4):
        for j in range(4 - i):
            if i + j:
                pol[f"x1^{i} x2^{j}"] = (lambda i, j: (lambda Y: std(Y)[:, 0] ** i * std(Y)[:, 1] ** j))(i, j)
    lib = [(f"D2[{k}]", 2, f) for k, f in pol.items()]
    lib += [("D1[x1]", 1, pol["x1^1 x2^0"]), ("D1[x2]", 1, pol["x1^0 x2^1"])]
    lib += [(k, 0, f) for k, f in pol.items()] + [("1", 0, lambda Y: np.ones(Y.shape[0]))]
    yield "coupled carts", t, Y, lib, dict(), {"D2[x1^1 x2^0]", "D2[x1^0 x2^1]"}

    t, C = RM.load("real_pend_a_1.txt", 0.0)
    Y = C[:, :1]
    G = {"x": lambda Y: Y[:, 0], "x^2/2": lambda Y: Y[:, 0] ** 2 / 2, "sin x": lambda Y: np.sin(Y[:, 0])}
    lib = [(f"D2[{k}]", 2, f) for k, f in G.items()]
    lib += [("D1[x]", 1, G["x"]), ("D1[x^2/2]", 1, G["x^2/2"])]
    lib += [("x", 0, G["x"]), ("x^2", 0, lambda Y: Y[:, 0] ** 2), ("x^3", 0, lambda Y: Y[:, 0] ** 3),
            ("sin x", 0, G["sin x"]), ("cos x", 0, lambda Y: np.cos(Y[:, 0])),
            ("1", 0, lambda Y: np.ones(Y.shape[0]))]
    yield "pendulum", t, Y, lib, dict(), {"D2[x]", "D2[sin x]"}


def build(t, Y, L, tg, opts):
    cols = [(nm, k, f(Y)) for nm, k, f in L]
    return RM.design(t, cols, (tg[0], tg[1], tg[2](Y)), **opts)


def main():
    out = {}
    rng = np.random.default_rng(7)
    for name, t, Y, lib, opts, truth in records():
        sh = np.array([sigma_hat(Y[:, c]) for c in range(Y.shape[1])])
        rec = dict(sigma_hat=sh.tolist(), true=sorted(truth), cands={})
        for tg in [c for c in lib if c[1] == 2]:
            L = [c for c in lib if c[0] != tg[0]]
            A, b = build(t, Y, L, tg, opts)
            An, sc = _column_normalize(A)
            obj = L0Objective(An, b, nu=1.0, rho=0.0)
            r = bnb(obj, k=SMAX, kappa0=1e-8, m=1, order=default_order(An, b), time_limit=120)
            S = sorted(r["top"][0][1])
            w = np.linalg.lstsq(An[:, S], b, rcond=None)[0]
            r0 = b - An[:, S] @ w
            Q_, _ = np.linalg.qr(An[:, S])
            proj = lambda v: v - Q_ @ (Q_.T @ v)
            rss = float(r0 @ r0)
            d2 = []
            for _ in range(NMC):
                Yp = Y + sh[None, :] * rng.standard_normal(Y.shape)
                Ap, bp = build(t, Yp, L, tg, opts)
                dr = proj((bp - (Ap / sc)[:, S] @ w) - r0)
                d2.append(float(dr @ dr))
            m_, v_ = float(np.mean(d2)), float(np.var(d2, ddof=1))
            g, h = v_ / (2 * m_), 2 * m_ ** 2 / v_
            p = float(chi2.sf(rss / g, h))
            rec["cands"][tg[0]] = dict(ratio=rss / m_, p=p, accept=bool(p >= ALPHA), h=h,
                                       rel=float(np.sqrt(rss) / np.linalg.norm(b)),
                                       support=[L[j][0] for j in S], in_true=tg[0] in truth)
            print(name, tg[0], "ratio %.1f p %.3g" % (rss / m_, p), rec["cands"][tg[0]]["support"], flush=True)
        out[name] = rec
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
