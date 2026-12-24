"""Theorem 1 experiments: which mechanical systems can be identified from position
records with derivative-free weak-form libraries.

Each system is simulated, only configuration coordinates are observed, and for every
candidate target atom D_t^2 G we
  (a) compute the representation floor at sigma = 0: the smallest relative weak-form
      residual ||b - A_S w|| / ||b|| over supports of size s = 1..8 (exact best subset by
      branch and bound),
  (b) run the primary selector (Gibbs best visited support + pruning) at
      sigma in {0, 1e-3, 1e-2} and score the support when a sparse truth exists.
Theorem 1 predicts which targets admit a relation (flat connection plus closed damping
form) and which do not.

Output: results_core/mech_systems.jsonl"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp, quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from wfsel.weakform import bump_windows  # noqa: E402
from wfsel.bayes import collapsed_gibbs  # noqa: E402
from wfsel.model import _column_normalize, _t_backward, _practical_filter  # noqa: E402
from certified import L0Objective  # noqa: E402
from bnb import bnb, default_order  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_core")
TAUS = (0.02, 0.05, 0.10)


# ------------------------------------------------------------------ design
def design(t, Y, atoms, target, Fin=None):
    """atoms: list of (name, k, G) with G(t, Y, F) -> (N,) ; column of D_t^k G is
    (-1)^k sum_n psi^(k)(t_n) G_n dt / sqrt(tau). Target likewise."""
    dt = t[1] - t[0]
    T = t[-1] - t[0]
    Ab, bb = [], []
    for fr in TAUS:
        tau = fr * T
        Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
        W = {0: Psi, 1: -dPsi, 2: ddPsi}
        nrm = dt / np.sqrt(tau)
        Ab.append(np.stack([W[k] @ G(t, Y, Fin) for _, k, G in atoms], 1) * nrm)
        _, kt, Gt = target
        bb.append((W[kt] @ Gt(t, Y, Fin)) * nrm)
    return np.vstack(Ab), np.concatenate(bb)


def residual_cov(t, Y, atoms, target, Fin, xi, sigmas, h=1e-6):
    """First-order covariance of b - A xi for generic atoms: R_c = B_c - sum_j xi_j D_jc,
    with B_c, D_jc = (+-) W_k diag(dG/dY_c) dt / sqrt(tau) (same signs as `design`)."""
    dt = t[1] - t[0]
    T = t[-1] - t[0]
    def dG(G, c):
        Yp, Ym = Y.copy(), Y.copy()
        Yp[:, c] += h
        Ym[:, c] -= h
        return (G(t, Yp, Fin) - G(t, Ym, Fin)) / (2 * h)
    M = None
    C = 0.0
    for c in range(Y.shape[1]):
        if sigmas[c] <= 0:
            continue
        blocks = []
        for fr in TAUS:
            tau = fr * T
            Psi, dPsi, ddPsi = bump_windows(t, tau, p=4)
            W = {0: Psi, 1: -dPsi, 2: ddPsi}
            nrm = dt / np.sqrt(tau)
            _, kt, Gt = target
            v = {0: np.zeros(t.size), 1: np.zeros(t.size), 2: np.zeros(t.size)}
            v[kt] += dG(Gt, c)
            for (nm, kj, Gj), x in zip(atoms, xi):
                if x != 0:
                    v[kj] -= x * dG(Gj, c)
            blocks.append(sum(W[kk] * v[kk][None, :] for kk in range(3)) * nrm)
        R = np.vstack(blocks)
        C = C + sigmas[c] ** 2 * (R @ R.T)
    return C


def certified_fit(t, Y, atoms, target, Fin, An, sc, b, pilot, k=8, kappa0=1e-3, mult=1.0):
    from baselib import sigma_hat
    from certified import restricted_variance, rho_required
    P = An.shape[1]
    sh = [sigma_hat(Y[:, c]) for c in range(Y.shape[1])]
    xi = np.zeros(P)
    if pilot.any():
        xi[pilot] = np.linalg.lstsq(An[:, pilot], b, rcond=None)[0] / sc[pilot]
    C = residual_cov(t, Y, atoms, target, Fin, xi, sh)
    nu = restricted_variance(C, An) if np.ndim(C) else 0.0
    rp = b - An[:, pilot] @ np.linalg.lstsq(An[:, pilot], b, rcond=None)[0] if pilot.any() else b
    nu = max(nu, float(rp @ rp) / max(len(b) - int(pilot.sum()), 1), 1e-300)
    rho = mult * rho_required(P, k, 0.1)
    obj = L0Objective(An, b, nu, rho)
    r = bnb(obj, k=k, kappa0=kappa0, m=1, order=default_order(An, b),
            incumbents=[list(np.where(pilot)[0])], time_limit=120)
    S = np.zeros(P, bool)
    S[r["top"][0][1]] = True
    return prune(An, b, S), r


def prune(An, b, S):
    if S.any():
        S = _t_backward(An, b, S, t_min=2.5)
    if S.any():
        S = _practical_filter(An, b, S, rel_tol=1e-4)
    return S


def floor_curve(An, b, smax=8):
    """Smallest relative residual over supports of size <= s (exact)."""
    out = []
    nb = float(np.linalg.norm(b))
    for s in range(1, smax + 1):
        obj = L0Objective(An, b, nu=1.0, rho=0.0)
        r = bnb(obj, k=s, kappa0=1e-8, m=1, order=default_order(An, b),
                max_nodes=400_000, time_limit=120)
        out.append(float(np.sqrt(obj.rss(r["top"][0][1])) / nb))
    return out


# ------------------------------------------------------------------ systems
def forcing(t):
    return 2.0 * np.sin(1.3 * t) + 1.5 * np.sin(2.9 * t + 0.4)


def sim(rhs, y0, T=30.0, dt=0.01):
    t = np.linspace(0.0, T, int(round(T / dt)) + 1)
    sol = solve_ivp(rhs, (0, T), y0, t_eval=t, rtol=1e-11, atol=1e-12, method="DOP853")
    assert sol.success
    return t, sol.y.T


def cartpole(friction):
    M, m, l, g, c = 1.0, 0.3, 0.5, 9.81, (0.2 if friction else 0.0)

    def rhs(t, s):
        x, th, vx, vt = s
        F = forcing(t)
        Mm = np.array([[M + m, m * l * np.cos(th)], [m * l * np.cos(th), m * l * l]])
        rhs_ = np.array([F - c * vx + m * l * np.sin(th) * vt * vt,
                         -m * g * l * np.sin(th)])
        a = np.linalg.solve(Mm, rhs_)
        return [vx, vt, a[0], a[1]]
    t, S = sim(rhs, [0.0, 1.0, 0.0, 0.0])
    Y = S[:, :2]
    k2 = m / (M + m)
    kap = m * l / (M + m)
    sx, st = (lambda t, Y, F: Y[:, 0]), (lambda t, Y, F: Y[:, 1])
    sin_, cos_ = (lambda t, Y, F: np.sin(Y[:, 1])), (lambda t, Y, F: np.cos(Y[:, 1]))
    atoms = [("D2[th]", 2, st), ("D2[sin th]", 2, sin_), ("D2[cos th]", 2, cos_),
             ("D2[th^2/2]", 2, lambda t, Y, F: 0.5 * Y[:, 1] ** 2),
             ("D2[x^2/2]", 2, lambda t, Y, F: 0.5 * Y[:, 0] ** 2),
             ("D2[x th]", 2, lambda t, Y, F: Y[:, 0] * Y[:, 1]),
             ("D2[x sin th]", 2, lambda t, Y, F: Y[:, 0] * np.sin(Y[:, 1])),
             ("D2[x cos th]", 2, lambda t, Y, F: Y[:, 0] * np.cos(Y[:, 1])),
             ("D1[x]", 1, sx), ("D1[th]", 1, st), ("D1[sin th]", 1, sin_),
             ("D1[cos th]", 1, cos_),
             ("1", 0, lambda t, Y, F: np.ones_like(t)), ("x", 0, sx), ("th", 0, st),
             ("sin th", 0, sin_), ("cos th", 0, cos_),
             ("sin th cos th", 0, lambda t, Y, F: np.sin(Y[:, 1]) * np.cos(Y[:, 1])),
             ("x^2", 0, lambda t, Y, F: Y[:, 0] ** 2), ("th^2", 0, lambda t, Y, F: Y[:, 1] ** 2),
             ("x sin th", 0, lambda t, Y, F: Y[:, 0] * np.sin(Y[:, 1])),
             ("F", 0, lambda t, Y, F: F), ("F sin th", 0, lambda t, Y, F: F * np.sin(Y[:, 1])),
             ("F cos th", 0, lambda t, Y, F: F * np.cos(Y[:, 1]))]
    # elliptic affine coordinate w(theta) = int_0^theta sqrt(1 - k2 cos^2 s) ds
    grid = np.linspace(-np.pi, np.pi, 4001)
    hv = np.sqrt(1 - k2 * np.cos(grid) ** 2)
    wv = np.concatenate([[0.0], np.cumsum(0.5 * (hv[1:] + hv[:-1]) * np.diff(grid))])
    wv -= np.interp(0.0, grid, wv)
    wfun = lambda t, Y, F: np.interp(Y[:, 1], grid, wv)
    hf = lambda Y: np.sqrt(1 - k2 * np.cos(Y[:, 1]) ** 2)
    oracle = [("D2[w(th)]", 2, wfun),
              ("sin th/h", 0, lambda t, Y, F: np.sin(Y[:, 1]) / hf(Y)),
              ("F cos th/h", 0, lambda t, Y, F: F * np.cos(Y[:, 1]) / hf(Y)),
              ("D1[x] cos th/h (not in D)", None, None)]
    targets = {
        "cart (D2[x])": (("D2[x]", 2, sx), atoms,
                         {"D2[sin th]": -kap, "F": 1 / (M + m), "D1[x]": -c / (M + m)}
                         if friction else {"D2[sin th]": -kap, "F": 1 / (M + m)}),
        "pole (D2[th])": (("D2[th]", 2, st), [a for a in atoms if a[0] != "D2[th]"], None),
    }
    if not friction:
        lib = [a for a in atoms if a[0] != "D2[th]"] + oracle[1:3]
        targets["pole, oracle atom (D2[w(th)])"] = (
            ("D2[w(th)]", 2, wfun), lib,
            {"sin th/h": -g / (l * np.sqrt(1.0)) * 0 - 1.0, "F cos th/h": -1.0})
    return dict(name="cart-pole" + (" with cart friction" if friction else ""),
                t=t, Y=Y, F=forcing(t), targets=targets,
                flat=True, predicted=1 if friction else 2)


def spherical_on_cart():
    M, m, l, g, c = 1.0, 0.4, 0.6, 9.81, 0.2

    def rhs(t, s):
        q, v = s[:3], s[3:]
        x, th, ph = q
        J = np.array([[1, l * np.cos(th) * np.cos(ph), -l * np.sin(th) * np.sin(ph)],
                      [0, l * np.cos(th) * np.sin(ph), l * np.sin(th) * np.cos(ph)],
                      [0, l * np.sin(th), 0.0]])
        Mm = np.diag([M, 0, 0]) + m * J.T @ J
        # bob acceleration = J qdd + dJ/dt qd ; compute dJ/dt qd by finite difference of J
        h = 1e-7
        qd = v
        Jp = np.array([[1, l * np.cos(th + h * qd[1]) * np.cos(ph + h * qd[2]),
                        -l * np.sin(th + h * qd[1]) * np.sin(ph + h * qd[2])],
                       [0, l * np.cos(th + h * qd[1]) * np.sin(ph + h * qd[2]),
                        l * np.sin(th + h * qd[1]) * np.cos(ph + h * qd[2])],
                       [0, l * np.sin(th + h * qd[1]), 0.0]])
        Jd = (Jp - J) / h
        F = forcing(t)
        grav = m * J.T @ np.array([0, 0, -g])
        Q = np.array([F - c * v[0], 0, 0]) + grav - m * J.T @ (Jd @ qd)
        a = np.linalg.solve(Mm, Q)
        return np.concatenate([v, a])
    t, S = sim(rhs, [0.0, 0.9, 0.0, 0.0, 0.0, 1.6], T=30.0)
    Y = S[:, :3]
    kap = m * l / (M + m)
    sx = lambda t, Y, F: Y[:, 0]
    st = lambda t, Y, F: Y[:, 1]
    sp_ = lambda t, Y, F: Y[:, 2]
    trig = {"sin th": lambda Y: np.sin(Y[:, 1]), "cos th": lambda Y: np.cos(Y[:, 1]),
            "sin ph": lambda Y: np.sin(Y[:, 2]), "cos ph": lambda Y: np.cos(Y[:, 2])}
    Gs = {"th": lambda Y: Y[:, 1], "ph": lambda Y: Y[:, 2],
          "sin th": trig["sin th"], "cos th": trig["cos th"],
          "sin th cos ph": lambda Y: np.sin(Y[:, 1]) * np.cos(Y[:, 2]),
          "sin th sin ph": lambda Y: np.sin(Y[:, 1]) * np.sin(Y[:, 2]),
          "cos th cos ph": lambda Y: np.cos(Y[:, 1]) * np.cos(Y[:, 2]),
          "ph sin^2 th": lambda Y: Y[:, 2] * np.sin(Y[:, 1]) ** 2,
          "th^2/2": lambda Y: 0.5 * Y[:, 1] ** 2, "ph^2/2": lambda Y: 0.5 * Y[:, 2] ** 2}
    atoms = [(f"D2[{k}]", 2, (lambda G: (lambda t, Y, F: G(Y)))(G)) for k, G in Gs.items()]
    atoms += [("D1[x]", 1, sx), ("D1[th]", 1, st), ("D1[ph]", 1, sp_)]
    st_terms = {"1": lambda Y: np.ones(Y.shape[0]), "x": lambda Y: Y[:, 0],
                "sin th": trig["sin th"], "cos th": trig["cos th"],
                "sin th cos th": lambda Y: np.sin(Y[:, 1]) * np.cos(Y[:, 1]),
                "sin ph": trig["sin ph"], "cos ph": trig["cos ph"],
                "sin th cos ph": Gs["sin th cos ph"], "sin th sin ph": Gs["sin th sin ph"]}
    atoms += [(k, 0, (lambda G: (lambda t, Y, F: G(Y)))(G)) for k, G in st_terms.items()]
    atoms += [("F", 0, lambda t, Y, F: F)]
    targets = {
        "cart (D2[x])": (("D2[x]", 2, sx), atoms,
                         {"D2[sin th cos ph]": -kap, "F": 1 / (M + m), "D1[x]": -c / (M + m)}),
        "polar angle (D2[th])": (("D2[th]", 2, st), [a for a in atoms if a[0] != "D2[th]"], None),
        "azimuth (D2[ph])": (("D2[ph]", 2, sp_), [a for a in atoms if a[0] != "D2[ph]"], None),
    }
    return dict(name="spherical pendulum on a cart", t=t, Y=Y, F=forcing(t),
                targets=targets, flat=False, predicted=1)


def double_pendulum():
    m1, m2, l1, l2, g = 1.0, 0.8, 1.0, 0.9, 9.81

    def rhs(t, s):
        a, b_, va, vb = s
        d = a - b_
        Mm = np.array([[(m1 + m2) * l1 ** 2, m2 * l1 * l2 * np.cos(d)],
                       [m2 * l1 * l2 * np.cos(d), m2 * l2 ** 2]])
        Q = np.array([-m2 * l1 * l2 * np.sin(d) * vb * vb - (m1 + m2) * g * l1 * np.sin(a),
                      m2 * l1 * l2 * np.sin(d) * va * va - m2 * g * l2 * np.sin(b_)])
        acc = np.linalg.solve(Mm, Q)
        return [va, vb, acc[0], acc[1]]
    t, S = sim(rhs, [0.7, -0.4, 0.0, 0.0], T=30.0)
    Y = S[:, :2]
    a1, a2 = (lambda Y: Y[:, 0]), (lambda Y: Y[:, 1])
    Gs = {"th1": a1, "th2": a2, "sin th1": lambda Y: np.sin(Y[:, 0]),
          "cos th1": lambda Y: np.cos(Y[:, 0]), "sin th2": lambda Y: np.sin(Y[:, 1]),
          "cos th2": lambda Y: np.cos(Y[:, 1]),
          "sin(th1-th2)": lambda Y: np.sin(Y[:, 0] - Y[:, 1]),
          "cos(th1-th2)": lambda Y: np.cos(Y[:, 0] - Y[:, 1]),
          "th1 th2": lambda Y: Y[:, 0] * Y[:, 1],
          "th1^2/2": lambda Y: 0.5 * Y[:, 0] ** 2, "th2^2/2": lambda Y: 0.5 * Y[:, 1] ** 2}
    atoms = [(f"D2[{k}]", 2, (lambda G: (lambda t, Y, F: G(Y)))(G)) for k, G in Gs.items()]
    atoms += [(f"D1[{k}]", 1, (lambda G: (lambda t, Y, F: G(Y)))(G))
              for k, G in list(Gs.items())[:6]]
    atoms += [(k, 0, (lambda G: (lambda t, Y, F: G(Y)))(G)) for k, G in Gs.items()]
    atoms += [("1", 0, lambda t, Y, F: np.ones_like(t))]
    targets = {
        "link 1 (D2[th1])": (("D2[th1]", 2, lambda t, Y, F: Y[:, 0]),
                             [a for a in atoms if a[0] != "D2[th1]"], None),
        "link 2 (D2[th2])": (("D2[th2]", 2, lambda t, Y, F: Y[:, 1]),
                             [a for a in atoms if a[0] != "D2[th2]"], None),
    }
    return dict(name="double pendulum", t=t, Y=Y, F=np.zeros_like(t), targets=targets,
                flat=False, predicted=0)


def polar_particle():
    """Anharmonic central force -(k + g r^2) u and isotropic damping -c u' (Cartesian u).
    The anharmonic term keeps u_1 and u_2 from solving one common linear ODE, which would
    make their columns linearly dependent on the trajectory."""
    k, g, c = 2.0, 1.0, 0.15

    def rhs(t, s):
        r, ph, vr, vp = s
        ar = r * vp * vp - (k + g * r * r) * r - c * vr
        ap = -2 * vr * vp / r - c * vp
        return [vr, vp, ar, ap]
    t, S = sim(rhs, [1.0, 0.0, 0.3, 1.1], T=30.0)
    Y = S[:, :2]
    Gs = {"r": lambda Y: Y[:, 0], "ph": lambda Y: Y[:, 1],
          "r cos ph": lambda Y: Y[:, 0] * np.cos(Y[:, 1]),
          "r sin ph": lambda Y: Y[:, 0] * np.sin(Y[:, 1]),
          "r^2/2": lambda Y: 0.5 * Y[:, 0] ** 2, "ph^2/2": lambda Y: 0.5 * Y[:, 1] ** 2,
          "r ph": lambda Y: Y[:, 0] * Y[:, 1], "cos ph": lambda Y: np.cos(Y[:, 1]),
          "sin ph": lambda Y: np.sin(Y[:, 1]),
          "r^3 cos ph": lambda Y: Y[:, 0] ** 3 * np.cos(Y[:, 1]),
          "r^3 sin ph": lambda Y: Y[:, 0] ** 3 * np.sin(Y[:, 1])}
    mk = lambda G: (lambda t, Y, F: G(Y))
    atoms2 = [(f"D2[{k_}]", 2, mk(G)) for k_, G in Gs.items()]
    atoms1 = [(f"D1[{k_}]", 1, mk(G)) for k_, G in Gs.items()]
    state = [(k_, 0, mk(G)) for k_, G in Gs.items()] + [("1", 0, lambda t, Y, F: np.ones_like(t))]
    lib = atoms2 + atoms1 + state
    targets = {
        "natural target D2[r]": (("D2[r]", 2, mk(Gs["r"])),
                                 [a for a in lib if a[0] != "D2[r]"], None),
        "natural target D2[ph]": (("D2[ph]", 2, mk(Gs["ph"])),
                                  [a for a in lib if a[0] != "D2[ph]"], None),
        "affine target D2[r cos ph]": (("D2[r cos ph]", 2, mk(Gs["r cos ph"])),
                                       [a for a in lib if a[0] != "D2[r cos ph]"],
                                       {"r cos ph": -k, "r^3 cos ph": -g, "D1[r cos ph]": -c}),
        "affine target D2[r sin ph]": (("D2[r sin ph]", 2, mk(Gs["r sin ph"])),
                                       [a for a in lib if a[0] != "D2[r sin ph]"],
                                       {"r sin ph": -k, "r^3 sin ph": -g, "D1[r sin ph]": -c}),
    }
    return dict(name="planar particle in polar coordinates", t=t, Y=Y, F=np.zeros_like(t),
                targets=targets, flat=True, predicted=2)


def curved_diag():
    """Lagrangian with metric diag(1 + y^2, 1) (curved), linear springs."""
    k1, k2 = 2.0, 3.0

    def rhs(t, s):
        x, y, vx, vy = s
        ax = (-2 * y * vx * vy - k1 * x) / (1 + y * y)
        ay = y * vx * vx - k2 * y
        return [vx, vy, ax, ay]
    t, S = sim(rhs, [0.8, 0.6, 0.0, 0.3], T=30.0)
    Y = S[:, :2]
    mk = lambda G: (lambda t, Y, F: G(Y))
    pol = {}
    for i in range(4):
        for j in range(4 - i):
            if i + j == 0:
                continue
            pol[f"x^{i} y^{j}"] = (lambda i, j: (lambda Y: Y[:, 0] ** i * Y[:, 1] ** j))(i, j)
    atoms = [(f"D2[{k_}]", 2, mk(G)) for k_, G in pol.items() if k_ not in ("x^1 y^0",)]
    atoms += [("D1[x]", 1, mk(lambda Y: Y[:, 0])), ("D1[y]", 1, mk(lambda Y: Y[:, 1]))]
    atoms += [(k_, 0, mk(G)) for k_, G in pol.items()] + [("1", 0, lambda t, Y, F: np.ones_like(t))]
    targets = {
        "x equation (D2[x])": (("D2[x]", 2, mk(lambda Y: Y[:, 0])), atoms, None),
        "y equation (D2[y])": (("D2[y]", 2, mk(lambda Y: Y[:, 1])),
                               [a for a in atoms if a[0] != "D2[x^0 y^1]"], None),
    }
    return dict(name="Lagrangian, metric diag(1 + y^2, 1)", t=t, Y=Y, F=np.zeros_like(t),
                targets=targets, flat=False, predicted=0)


def coupled_momentum():
    """Benchmark coupled 2-DOF momentum form d/dt[M(q) q'] = F(q),
    M = I + a Hess(x^2 y / 2): flat, affine coordinates x + a x y and y + a x^2/2."""
    a_, k1, k2, c_, d_ = 0.5, 3.0, 2.0, 1.0, 0.2

    def rhs(t, s):
        x, y, vx, vy = s
        Mm = np.array([[1 + a_ * y, a_ * x], [a_ * x, 1.0]])
        F = np.array([-(k1 + c_) * x + c_ * y - d_ * vx, c_ * x - (k2 + c_) * y])
        acc = np.linalg.solve(Mm, F - a_ * np.array([2 * vx * vy, vx * vx]))
        return [vx, vy, acc[0], acc[1]]
    t, S = sim(rhs, [0.8, -0.5, 0.0, 0.0], T=20.0)
    Y = S[:, :2]
    mk = lambda G: (lambda t, Y, F: G(Y))
    pol = {}
    for i in range(4):
        for j in range(4 - i):
            pol[f"x^{i} y^{j}"] = (lambda i, j: (lambda Y: Y[:, 0] ** i * Y[:, 1] ** j))(i, j)
    atoms = [(f"D2[{nm}]", 2, mk(G)) for nm, G in
             (("x^2/2", lambda Y: 0.5 * Y[:, 0] ** 2), ("x y", lambda Y: Y[:, 0] * Y[:, 1]),
              ("y^2/2", lambda Y: 0.5 * Y[:, 1] ** 2),
              ("x^2 y/2", lambda Y: 0.5 * Y[:, 0] ** 2 * Y[:, 1]),
              ("x y^2/2", lambda Y: 0.5 * Y[:, 0] * Y[:, 1] ** 2))]
    atoms += [("D1[x]", 1, mk(lambda Y: Y[:, 0])), ("D1[y]", 1, mk(lambda Y: Y[:, 1]))]
    atoms += [(nm, 0, mk(G)) for nm, G in pol.items()]
    targets = {
        "x equation (D2[x])": (("D2[x]", 2, mk(lambda Y: Y[:, 0])), atoms,
                               {"D2[x y]": -a_, "x^1 y^0": -(k1 + c_), "x^0 y^1": c_, "D1[x]": -d_}),
        "y equation (D2[y])": (("D2[y]", 2, mk(lambda Y: Y[:, 1])), atoms,
                               {"D2[x^2/2]": -a_, "x^1 y^0": c_, "x^0 y^1": -(k2 + c_)}),
    }
    return dict(name="coupled momentum form", t=t, Y=Y, F=np.zeros_like(t), targets=targets,
                flat=True, predicted=2)


SYSTEMS = [lambda: cartpole(True), lambda: cartpole(False), spherical_on_cart,
           double_pendulum, polar_particle, curved_diag, coupled_momentum]
if os.environ.get("MECH_ONLY") == "coupled":
    SYSTEMS = [coupled_momentum]


def f1(names, S, truth):
    if truth is None:
        return None
    sel = {names[j] for j in np.where(S)[0]}
    tr = set(truth)
    tp = len(sel & tr)
    if tp == 0:
        return 0.0
    p, r = tp / len(sel), tp / len(tr)
    return 2 * p * r / (p + r)


def main():
    os.makedirs(OUT, exist_ok=True)
    out = open(os.path.join(OUT, "mech_systems%s.jsonl" % os.environ.get("MECH_SUFFIX", "")), "w")
    for mk_sys in SYSTEMS:
        sysd = mk_sys()
        t, Y0, Fin = sysd["t"], sysd["Y"], sysd["F"]
        for tname, (target, lib, truth) in sysd["targets"].items():
            lib = [a for a in lib if a[1] is not None]
            names = [a[0] for a in lib]
            rec = dict(system=sysd["name"], target=tname, P=len(lib), flat=sysd["flat"],
                       predicted_relations=sysd["predicted"], truth=truth)
            A, b = design(t, Y0, lib, target, Fin)
            An, sc = _column_normalize(A)
            rec["floor"] = floor_curve(An, b)
            res = {}
            K_C = int(os.environ.get("CERT_K", "8"))
            K0_C = float(os.environ.get("CERT_KAPPA0", "1e-3"))
            M_C = float(os.environ.get("CERT_MULT", "1.0"))
            for sig in (0.0, 1e-3, 1e-2):
                f1s, sizes, rels, f1c = [], [], [], []
                for seed in range(5):
                    rng = np.random.default_rng(seed)
                    Y = Y0 + sig * Y0.std(0)[None, :] * rng.standard_normal(Y0.shape)
                    A, b = design(t, Y, lib, target, Fin)
                    An, sc = _column_normalize(A)
                    zs, _, info = collapsed_gibbs(An, b, pi_0=0.1, n_iter=300, n_chains=2,
                                                  seed=seed)
                    S = prune(An, b, info["map_z"].copy())
                    if truth is not None:
                        Sc, _ = certified_fit(t, Y, lib, target, Fin, An, sc, b,
                                              S if S.any() else info["map_z"],
                                              k=K_C, kappa0=K0_C, mult=M_C)
                        f1c.append(f1(names, Sc, truth))
                    sizes.append(int(S.sum()))
                    if S.any():
                        w = np.linalg.lstsq(An[:, S], b, rcond=None)[0]
                        rels.append(float(np.linalg.norm(b - An[:, S] @ w) / np.linalg.norm(b)))
                    else:
                        rels.append(1.0)
                    v = f1(names, S, truth)
                    if v is not None:
                        f1s.append(v)
                    if seed == 0:
                        res.setdefault("selected_seed0", {})[str(sig)] = \
                            [names[j] for j in np.where(S)[0]]
                res[str(sig)] = dict(f1=float(np.mean(f1s)) if f1s else None,
                                     f1_cert=float(np.mean(f1c)) if f1c else None,
                                     size=float(np.mean(sizes)), rel_resid=float(np.median(rels)))
            rec["runs"] = res
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(sysd["name"], "|", tname, "| floor", np.round(rec["floor"], 5).tolist(),
                  "|", {k: v for k, v in res.items() if k != "selected_seed0"}, flush=True)
    out.close()
    print("DONE")


if __name__ == "__main__":
    main()
