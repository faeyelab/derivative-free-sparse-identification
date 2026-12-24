"""Silverbox: baselines with their sparsity threshold tuned on validation.

MSTLS: half-width set x threshold lambda in 10^linspace(-4, 0, 17), on unit-norm columns and
target, chosen by validation simulation error (instead of the WSINDy loss).
SINDy (strong form): Savitzky-Golay window in {3 (degree 2), 5, 7, 9, 11 (degree 4)} x STLSQ
threshold from the scale-adaptive grid of the benchmark (wfsel/baselines._lam_grid), chosen by
validation simulation error (instead of EBIC).
Same split, library, simulation and error as silverbox.py.
Output: results_core/silverbox_tuned.json"""
import json
import os

import numpy as np
from scipy.signal import savgol_filter

import silverbox as SB
from silverbox import (weak_design, WIDTHS, NAMES, LIB, DT, rmse_mv, mstls, _column_normalize,
                       _normalize)
from wfsel.baselines import stlsq, _lam_grid

LAMS = 10.0 ** np.linspace(-4, 0, 17)


def mstls_lam(A, b, lam):
    An, sc = _column_normalize(A)
    nb = np.linalg.norm(b)
    return mstls(An, b / nb, lambdas=np.array([lam])) * nb / sc


def strong_design(y, u, win):
    deg = 2 if win == 3 else 4
    yd = savgol_filter(y, win, deg, deriv=1, delta=DT)
    ydd = savgol_filter(y, win, deg, deriv=2, delta=DT)
    ud = savgol_filter(u, win, deg, deriv=1, delta=DT)
    cols = []
    for nm, k, G, dG in LIB:
        cols.append(ud if nm == "D1[u]" else (dG(y, u) * yd if k == 1 else G(y, u)))
    e = max(win, 10)
    return _normalize(np.stack(cols, 1)[e:-e], ydd[e:-e])


def main():
    d = SB.load()
    y, u, tr = d["y"], d["u"], d["train"]
    ntr = int(0.8 * tr.size)
    fi, vi = tr[:ntr], tr[ntr:]
    out = {}
    # MSTLS
    best = None
    for W in WIDTHS:
        A, b, _ = weak_design(y[fi], u[fi], W)
        for lam in LAMS:
            c = mstls_lam(A, b, lam)
            e = rmse_mv(c, y[vi], u[vi]) if np.any(c != 0) else float("inf")
            if best is None or e < best[0]:
                best = (e, W, float(lam))
    e, W, lam = best
    A, b, _ = weak_design(y[tr], u[tr], W)
    c = mstls_lam(A, b, lam)
    out["MSTLS, threshold tuned"] = dict(widths=list(W), lam=lam, val=e,
                                         terms=[n for n, x in zip(NAMES, c) if x != 0],
                                         **{sp: rmse_mv(c, y[d[sp]], u[d[sp]]) for sp in ("test_ms", "arrow_noex", "arrow")})
    print(out["MSTLS, threshold tuned"], flush=True)
    # SINDy
    best = None
    for win in (3, 5, 7, 9, 11):
        An, bn, un = strong_design(y[fi], u[fi], win)
        for lam in _lam_grid(An, bn):
            c = stlsq(An, bn, lam=lam) / un
            e = rmse_mv(c, y[vi], u[vi]) if np.any(c != 0) else float("inf")
            if best is None or e < best[0]:
                best = (e, win, float(lam))
    e, win, lam = best
    An, bn, un = strong_design(y[tr], u[tr], win)
    c = stlsq(An, bn, lam=lam) / un
    out["SINDy, threshold tuned"] = dict(window=win, lam=lam, val=e,
                                         terms=[n for n, x in zip(NAMES, c) if x != 0],
                                         **{sp: rmse_mv(c, y[d[sp]], u[d[sp]]) for sp in ("test_ms", "arrow_noex", "arrow")})
    print(out["SINDy, threshold tuned"], flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(SB.OUT), "silverbox_tuned.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
