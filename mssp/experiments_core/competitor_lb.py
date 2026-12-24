"""Proposition 1: a lower bound on the error of ANY support selector.

For two parameter vectors theta (true system) and theta' (a competing sparse model that
differs in the support of equation e), the observations are Gaussian with the same
covariance and means x(t_n) and x'(t_n). For any selector,
    P_theta(S_hat != S*) + P_theta'(S_hat != S') >= 1 - TV = 2 Phi(-d/2),
    d^2 = sum_n sum_c (x_c(t_n) - x'_c(t_n))^2 / sigma_c^2.
The competitor of each equation is the support missing one true term and holding at most
two other library terms that best fits the clean weak-form target (exact search); its
coefficients are the clean least-squares fit. The competitor ODE (other equations
unchanged) is simulated from the same initial state. d scales as 1/sigma.
Output: results_core/competitor_lb.jsonl"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from baselib import make_data, deployed_design  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from wfsel.systems import ALL_SYSTEMS, _t_grid  # noqa: E402
from certified import L0Objective  # noqa: E402
from bnb import bnb, default_order  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
H = 1e-5


def term_value(ft, x, v, a, t):
    """Value of a library term at state x (vector), velocity v, acceleration a, time t,
    split as (coefficient of the highest derivative a, remainder)."""
    X = x[None, :]
    if ft.kind == "state":
        return 0.0, float(ft.f(X)[0])
    if ft.kind == "forcing":
        return 0.0, float(ft.f(np.array([t]))[0])
    # derivative atoms on a scalar position (second-order targets)
    G = lambda z: float(ft.G(np.array([[z]]))[0])
    g1 = (G(x[0] + H) - G(x[0] - H)) / (2 * H)
    g2 = (G(x[0] + H) - 2 * G(x[0]) + G(x[0] - H)) / (H * H)
    if ft.kind == "deriv" or (ft.kind == "totdev" and ft.order == 1):
        return 0.0, g1 * v
    return g1, g2 * v * v          # D_t^2 G = G' a + G'' v^2


def competitor_rhs(sysd, e, feats, coef):
    base = sysd.rhs
    if sysd.second_order:
        def rhs(t, s):
            x, v = s[:1], s[1]
            lead, rest = 0.0, 0.0
            for ft, c in zip(feats, coef):
                if c == 0:
                    continue
                l_, r_ = term_value(ft, x, v, None, t)
                lead += c * l_
                rest += c * r_
            return [v, rest / (1.0 - lead)]
        return rhs

    def rhs(t, s):
        out = list(base(t, s))
        X = np.asarray(s)[None, :]
        val = 0.0
        for ft, c in zip(feats, coef):
            if c == 0:
                continue
            val += c * (float(ft.f(X)[0]) if ft.kind == "state" else float(ft.f(np.array([t]))[0]))
        out[e] = val
        return out
    return rhs


def simulate_with(sysd, rhs, seed=0):
    rng = np.random.default_rng(seed)
    x0 = sysd.x0 * (1.0 + sysd.x0_jitter * rng.standard_normal(sysd.x0.shape))
    t = _t_grid(sysd)
    method = "LSODA" if sysd.stiff else "RK45"
    sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-12, method=method)
    if not sol.success or sol.y.shape[1] != t.size:
        return None
    Y = sol.y.T
    return Y[:, :1] if sysd.second_order else Y


def main():
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, "competitor_lb.jsonl"), "w")
    for sysd in ALL_SYSTEMS:
        _, t, X, Xc = make_data(sysd.name, 0.0, 0)
        nq = 1 if sysd.second_order else Xc.shape[1]
        for e in range(nq):
            des = deployed_design(sysd, t, Xc, e, 0.0)
            A, b, names = des["A"], des["b"], des["names"]
            An, sc = _column_normalize(A)
            P = An.shape[1]
            truth = sysd.truth[e]
            S_idx = [names.index(k) for k in truth]
            best = None
            for j in S_idx:
                keep = [i for i in S_idx if i != j]
                junk = [i for i in range(P) if i not in S_idx]
                if keep:
                    Pk = An[:, keep] @ np.linalg.pinv(An[:, keep])
                    r = b - Pk @ b
                    Z = An[:, junk] - Pk @ An[:, junk]
                else:
                    r, Z = b.copy(), An[:, junk]
                ok = np.linalg.norm(Z, axis=0) > 1e-12
                cols = [junk[i] for i in range(len(junk)) if ok[i]]
                obj = L0Objective(Z[:, ok], r, nu=0.5, rho=0.0)
                res = bnb(obj, k=2, kappa0=1e-8, m=1, order=default_order(Z[:, ok], r))
                S = keep + [cols[i] for i in res["top"][0][1]]
                rss = obj.rss(res["top"][0][1])
                if best is None or rss < best[0]:
                    best = (rss, S, names[j])
            rss, S, dropped = best
            w = np.zeros(P)
            w[S] = np.linalg.lstsq(An[:, S], b, rcond=None)[0] / sc[S]
            rhs = competitor_rhs(sysd, e, des["feats"], w)
            Y2 = simulate_with(sysd, rhs, seed=0)
            rec = dict(system=sysd.name, group=sysd.group, eq=e, dropped=dropped,
                       competitor=[names[i] for i in S], truth=list(truth),
                       rel_rss=float(np.sqrt(rss) / np.linalg.norm(b)))
            if Y2 is None or not np.all(np.isfinite(Y2)):
                rec.update(d1=None, lb={})
            else:
                sd = Xc.std(0)
                d1 = float(np.sqrt(np.sum(((Xc - Y2) / sd[None, :]) ** 2)))  # d at sigma = 1
                rec["d1"] = d1
                rec["lb"] = {str(s_): float(2 * norm.cdf(-0.5 * d1 / s_))
                             for s_ in (1e-3, 1e-2, 5e-2)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["system"], e, "drop", dropped, "->", rec["competitor"],
                  "rel_rss=%.2e" % rec["rel_rss"], "d1=", rec.get("d1"),
                  {k: round(v, 3) for k, v in rec["lb"].items()}, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
