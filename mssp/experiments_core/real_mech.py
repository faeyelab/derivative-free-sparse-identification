"""Theorem 1 on physical records.

Schmidt & Lipson (2009) motion-tracked records:
  real_double_pend_h_1   chaotic double pendulum, two angles (curved metric: Theorem 1 admits
                         no order-two derivative-free relation)
  real_double_linear_h_1 two carts coupled by springs (flat: two relations)
  real_pend_a_1          single pendulum (one degree of freedom: one relation)
For each record and target we compute the smallest relative weak-form residual reachable
with s = 1..8 terms (exact best subset), on trapezoid quadrature over the actual timestamps,
for the derivative-free library L_D and, for the double pendulum, for L_V = L_D plus the
velocity-dependent terms of the Euler-Lagrange equations, cos(th1-th2) th_j'' and
sin(th1-th2) th_j'^2. These are outside D; their weak columns use the recorded angular-
velocity channels (integration by parts once). Output: results_core/real_mech.json"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
import _paths  # noqa: F401,E402
from wfsel.weakform import bump_windows  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from certified import L0Objective  # noqa: E402
from bnb import bnb, default_order  # noqa: E402

DATA = os.path.join(_paths.CORE, "data", "invar_datasets")
OUT = os.path.join(os.path.dirname(HERE), "results_core", "real_mech.json")


def load(fname, trial):
    d = np.loadtxt(os.path.join(DATA, fname), comments="%")
    d = d[d[:, 0] == trial]
    return d[:, 1], d[:, 2:]


def trapz_w(t):
    w = np.empty_like(t)
    w[1:-1] = 0.5 * (t[2:] - t[:-2])
    w[0] = 0.5 * (t[1] - t[0])
    w[-1] = 0.5 * (t[-1] - t[-2])
    return w


def design(t, cols, target, fracs=(0.02, 0.05, 0.10), nogap=False):
    """fracs: test-function half-widths as fractions of T. nogap: drop every window whose
    support touches a sampling gap (the double pendulum turns up to a radian across a gap).
    cols: list of (name, kind, f) with kind in {0,1,2} = D_t^k applied to f(t) (a sampled
    array), or ('ibp', f, g) meaning int psi f g' handled as -int (psi f)' g (needs f' = df)."""
    T = t[-1] - t[0]
    w = trapz_w(t)
    dtm = np.median(np.diff(t))
    gaps = np.where(np.diff(t) > 1.5 * dtm)[0]
    A, b = [], []
    for fr in fracs:
        tau = fr * T
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
        W = {0: Psi, 1: -dPsi, 2: ddPsi}
        nrm = 1.0 / np.sqrt(tau)
        keep = np.ones(Psi.shape[0], bool)
        if nogap:
            sup = Psi > 0
            for g in gaps:
                keep &= ~(sup[:, g] | sup[:, g + 1])
        blk = []
        for c in cols:
            if c[1] == "ibp":
                f, df, g = c[2]
                # int psi f g' dt = -int (psi' f + psi f') g dt
                blk.append(-(dPsi @ (f * g * w) + Psi @ (df * g * w)) * nrm)
            else:
                blk.append((W[c[1]] @ (c[2] * w)) * nrm)
        A.append(np.stack(blk, 1)[keep])
        b.append(((W[target[1]] @ (target[2] * w)) * nrm)[keep])
    return np.vstack(A), np.concatenate(b)


def floors(A, b, smax=8):
    An, _ = _column_normalize(A)
    nb = np.linalg.norm(b)
    out, sup = [], []
    for s in range(1, smax + 1):
        obj = L0Objective(An, b, nu=0.5, rho=0.0)
        r = bnb(obj, k=s, kappa0=1e-8, m=1, order=default_order(An, b), time_limit=120)
        out.append(float(np.sqrt(obj.rss(r["top"][0][1])) / nb))
        sup.append(r["top"][0][1])
    return out, sup


def double_pendulum(trial, fracs=(0.01, 0.02)):
    t, C = load("real_double_pend_h_1.txt", trial)
    th1, th2, w1, w2 = C[:, 0], C[:, 1], C[:, 2], C[:, 3]
    dl = th1 - th2
    dD = w1 - w2
    base = {"th1": th1, "th2": th2, "sin th1": np.sin(th1), "cos th1": np.cos(th1),
            "sin th2": np.sin(th2), "cos th2": np.cos(th2), "sin(th1-th2)": np.sin(dl),
            "cos(th1-th2)": np.cos(dl)}
    LD = [(f"D2[{k}]", 2, v) for k, v in base.items()]
    LD += [("D1[th1]", 1, th1), ("D1[th2]", 1, th2)]
    LD += [(k, 0, v) for k, v in base.items()] + [("1", 0, np.ones_like(t))]
    LV = LD + [("cos(th1-th2) th1''", "ibp", (np.cos(dl), -np.sin(dl) * dD, w1)),
               ("cos(th1-th2) th2''", "ibp", (np.cos(dl), -np.sin(dl) * dD, w2)),
               ("sin(th1-th2) th1'^2", 0, np.sin(dl) * w1 ** 2),
               ("sin(th1-th2) th2'^2", 0, np.sin(dl) * w2 ** 2)]
    res = {}
    for tg, arr in (("th1", th1), ("th2", th2)):
        tgt = (f"D2[{tg}]", 2, arr)
        for lab, L in (("D", LD), ("D+velocity", LV)):
            L2 = [c for c in L if c[0] != tgt[0]]
            A, b = design(t, L2, tgt, fracs=fracs, nogap=True)
            fl, sp = floors(A, b)
            res[f"{tg}|{lab}"] = dict(floor=fl, P=len(L2), rows=int(A.shape[0]),
                                      support4=[L2[j][0] for j in sp[3]],
                                      support3=[L2[j][0] for j in sp[2]])
    return dict(n=int(t.size), T=float(t[-1] - t[0]),
                gaps=int((np.diff(t) > 1.5 * np.median(np.diff(t))).sum()), res=res)


def coupled_carts():
    t, C = load("real_double_linear_h_1.txt", 0)
    x1, x2 = C[:, 0], C[:, 1]
    x1 = (x1 - x1.mean()) / x1.std()
    x2 = (x2 - x2.mean()) / x2.std()
    pol = {}
    for i in range(4):
        for j in range(4 - i):
            if i + j:
                pol[f"x1^{i} x2^{j}"] = x1 ** i * x2 ** j
    L = [(f"D2[{k}]", 2, v) for k, v in pol.items() if k not in ("x1^1 x2^0", "x1^0 x2^1")]
    L += [("D1[x1]", 1, x1), ("D1[x2]", 1, x2)] + [(k, 0, v) for k, v in pol.items()]
    L += [("1", 0, np.ones_like(t))]
    res = {}
    for tg, arr in (("x1", x1), ("x2", x2)):
        A, b = design(t, L, (f"D2[{tg}]", 2, arr))
        fl, sp = floors(A, b)
        res[tg] = dict(floor=fl, P=len(L), support2=[L[j][0] for j in sp[1]],
                       support3=[L[j][0] for j in sp[2]])
    return dict(n=int(t.size), T=float(t[-1] - t[0]), res=res)


def single_pendulum():
    t, C = load("real_pend_a_1.txt", 0)
    q = C[:, 0]
    base = {"x": q, "x^2": q ** 2, "x^3": q ** 3, "sin x": np.sin(q), "cos x": np.cos(q)}
    L = [(k, 0, v) for k, v in base.items()] + [("1", 0, np.ones_like(t)), ("D1[x]", 1, q),
                                                 ("D1[x^2/2]", 1, q ** 2 / 2),
                                                 ("D2[x^2/2]", 2, q ** 2 / 2),
                                                 ("D2[sin x]", 2, np.sin(q))]
    A, b = design(t, L, ("D2[x]", 2, q))
    fl, sp = floors(A, b)
    return dict(n=int(t.size), res={"x": dict(floor=fl, P=len(L), support1=[L[j][0] for j in sp[0]],
                                              support2=[L[j][0] for j in sp[1]])})


def main():
    out = {"double_pendulum_trial0": double_pendulum(0.0),
           "double_pendulum_trial1": double_pendulum(1.0),
           "double_pendulum_trial0_narrow": double_pendulum(0.0, (0.006, 0.01, 0.015)),
           "double_pendulum_trial1_narrow": double_pendulum(1.0, (0.006, 0.01, 0.015)),
           "coupled_carts": coupled_carts(), "single_pendulum": single_pendulum()}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, v in out.items():
        for tg, r in v["res"].items():
            print(k, tg, "P", r["P"], "floor", np.round(r["floor"], 4).tolist(),
                  {kk: vv for kk, vv in r.items() if kk.startswith("support")})


if __name__ == "__main__":
    main()
