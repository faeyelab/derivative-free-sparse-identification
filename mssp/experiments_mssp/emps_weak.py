"""Weak-form identification of the EMPS drive from encoder positions and the force command.

Relation sought (direct dynamic model of the benchmark, Janot et al. 2019, eq. (3)):
    qdd = F/M - (Fv/M) qd - (Fc/M) sign(qd) - off/M .
Coulomb friction is not in the derivative-free class D (Theorem 1(a): the force is not polynomial in the
velocity). It needs only the sign of the velocity, which changes at the turning points of the position
record. We locate the turning points from positions (Savitzky-Golay slope over 0.1 s, each crossing moved
to the extremum of the smoothed position) and use s(t) = sign(qd(t)) as a known time function. The same
switching times give the positive-travel function g+(t) (net displacement accumulated while moving
forward), whose derivative qd * [qd > 0] carries the asymmetric viscous friction of the benchmark's
second model, again without differentiating the data.

Library (target D2[q]): D1[q], D1[g+], s, 1, F, and distractors z, z^2, z^3 (position-dependent
force, z = centred and scaled position), D1[z^2/2] (position-dependent damping) and s*z
(position-dependent Coulomb friction). An input-derivative term D1[F] was tried first and dropped: the
benchmark force is a held command, and an inverse-model cross-test that rebuilds F from a relation
containing dF/dt uses the target itself.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments_core"))
sys.path.insert(0, os.path.join(ROOT, "experiments_base"))
import _paths  # noqa: F401,E402
from baselib import fit_deployed, sigma_hat, mstls  # noqa: E402
from wfsel.model import _column_normalize, _t_backward, _practical_filter  # noqa: E402
from wfsel.refine import _ols  # noqa: E402
from wfsel.baselines import stlsq_bic, _normalize  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective, rho_required  # noqa: E402

DT = 1e-3
OPTS = {"ebic_refine": False, "bootstrap": False}
WIDTHS = [(10, 20, 40), (20, 40, 80), (40, 80, 160), (60, 120, 240)]
Q_MID, Q_HALF = 0.123, 0.123  # centring of the distractor coordinate z (m)
CORE = ["F", "D1[q]", "s", "1"]
CORE_ASYM = CORE + ["D1[g+]"]


# ------------------------------------------------------------ switching signal from positions
def turning_points(q, win=101):
    """Indices where the velocity changes sign, found from positions only."""
    qs = savgol_filter(q, win, 3)
    v = savgol_filter(q, win, 3, deriv=1, delta=DT)
    amp = np.abs(v).max()
    s = np.where(v > 0.02 * amp, 1, np.where(v < -0.02 * amp, -1, 0))
    nz = np.where(s != 0)[0]
    tps = []
    last = s[nz[0]]
    first_sign = int(last)
    for i in nz[1:]:
        if s[i] != last:
            j0 = max(i - win, 0)
            seg = qs[j0:i + 1]
            j = j0 + (int(np.argmax(seg)) if last > 0 else int(np.argmin(seg)))
            tps.append(j)
            last = s[i]
    return np.array(tps, int), first_sign


def switching_signals(q, win=101):
    tps, s0 = turning_points(q, win)
    N = q.size
    s = np.empty(N)
    edges = np.r_[0, tps, N]
    sign = s0
    for a, b in zip(edges[:-1], edges[1:]):
        s[a:b] = sign
        sign = -sign
    # g+(t): forward travel, built from q at the switching times and q(t)
    gp = np.zeros(N)
    acc = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if s[a] > 0:
            gp[a:b] = acc + (q[a:b] - q[a])
            acc += q[b - 1] - q[a]
        else:
            gp[a:b] = acc
    return s, gp, tps


# ------------------------------------------------------------ library and weak design
def make_library():
    z = lambda q: (q - Q_MID) / Q_HALF
    dz = 1.0 / Q_HALF
    one = lambda q, F, s, gp: np.ones_like(q)
    zero = lambda q, F, s, gp: np.zeros_like(q)
    # (name, order, G(q, F, s, gp), dG/dq)
    return [
        ("D1[q]", 1, lambda q, F, s, gp: q, one),
        ("D1[g+]", 1, lambda q, F, s, gp: gp, lambda q, F, s, gp: (s > 0).astype(float)),
        ("s", 0, lambda q, F, s, gp: s, zero),
        ("1", 0, one, zero),
        ("F", 0, lambda q, F, s, gp: F, zero),
        ("z", 0, lambda q, F, s, gp: z(q), lambda q, F, s, gp: dz * np.ones_like(q)),
        ("z^2", 0, lambda q, F, s, gp: z(q) ** 2, lambda q, F, s, gp: 2 * dz * z(q)),
        ("z^3", 0, lambda q, F, s, gp: z(q) ** 3, lambda q, F, s, gp: 3 * dz * z(q) ** 2),
        ("D1[z^2/2]", 1, lambda q, F, s, gp: 0.5 * z(q) ** 2, lambda q, F, s, gp: dz * z(q)),
        ("s*z", 0, lambda q, F, s, gp: s * z(q), lambda q, F, s, gp: dz * s),
    ]


LIB = make_library()
NAMES = [a[0] for a in LIB]


def windows(N, m):
    """Sparse W_k (k = 0, 1, 2): columns of D_t^k G are W_k @ G; bumps (1 - z^2)^4,
    half-width m samples, centres every 0.4 m samples, rows scaled by dt / sqrt(tau)."""
    tau = m * DT
    zz = np.arange(-m, m + 1) / m
    om = 1.0 - zz ** 2
    p = 4
    k0 = om ** p
    k1 = -2 * p * zz * om ** (p - 1) / tau
    k2 = (-2 * p * om ** (p - 1) + 4 * p * (p - 1) * zz ** 2 * om ** (p - 2)) / tau ** 2
    step = max(int(round(0.4 * m)), 1)
    centers = np.arange(m, N - m, step)
    rows = np.repeat(np.arange(centers.size), 2 * m + 1)
    cols = (centers[:, None] + np.arange(-m, m + 1)[None, :]).ravel()
    nrm = DT / np.sqrt(tau)
    mk = lambda kv: sp.csr_matrix((np.tile(kv, centers.size) * nrm, (rows, cols)),
                                  shape=(centers.size, N))
    return {0: mk(k0), 1: mk(-k1), 2: mk(k2), "centers": centers, "m": m}


def weak_design(q, F, s, gp, widths, idx=None):
    """Design on the samples idx (contiguous range) of the record."""
    if idx is not None:
        q, F, s, gp = q[idx], F[idx], s[idx], gp[idx]
    Ws = [windows(q.size, m) for m in widths]
    A = np.vstack([np.stack([W[k] @ G(q, F, s, gp) for _, k, G, _ in LIB], 1) for W in Ws])
    b = np.concatenate([W[2] @ q for W in Ws])
    return A, b, Ws


def noise_part(Ws, q, F, s, gp, xi, sigma, An):
    blocks = []
    for W in Ws:
        R = W[2].copy()
        for (nm, k, G, dG), x in zip(LIB, xi):
            if x != 0:
                R = R - x * (W[k] @ sp.diags(dG(q, F, s, gp)))
        blocks.append(R)
    R = sp.vstack(blocks).tocsr()
    U, sv, _ = np.linalg.svd(An, full_matrices=False)
    U = U[:, sv > 1e-10 * sv[0]]
    RU = R.T @ U
    return float(sigma ** 2 * np.linalg.eigvalsh(RU.T @ RU)[-1])


# ------------------------------------------------------------ selectors
def cws(A, b, Ws, q, F, s, gp, seed=0, sigma=None, kappa0=1e-3, k=8):
    r = fit_deployed(A, b, seed, OPTS)
    pilot = r["support"] if r["support"].any() else r["map_support"]
    An, sc = _column_normalize(A)
    P = An.shape[1]
    xi = np.zeros(P)
    if pilot.any():
        xi[pilot] = _ols(An[:, pilot], b) / sc[pilot]
    sig = sigma_hat(q) if sigma is None else sigma
    nu_noise = noise_part(Ws, q, F, s, gp, xi, sig, An)
    rp = b - An[:, pilot] @ _ols(An[:, pilot], b) if pilot.any() else b
    nu_res = float(rp @ rp) / max(len(b) - int(pilot.sum()), 1)
    nu = max(nu_noise, nu_res)
    obj = L0Objective(An, b, nu, 2.0 * rho_required(P, k, 0.1))
    rb = bnb(obj, k=k, kappa0=kappa0, m=5, order=default_order(An, b),
             incumbents=[list(np.where(pilot)[0])], time_limit=300)
    S = np.zeros(P, bool)
    S[rb["top"][0][1]] = True
    S = _t_backward(An, b, S, t_min=2.5) if S.any() else S
    S = _practical_filter(An, b, S, rel_tol=1e-4) if S.any() else S
    coef = np.zeros(P)
    coef[S] = _ols(An[:, S], b) / sc[S]
    pc = np.zeros(P)
    if pilot.any():
        pc[pilot] = _ols(An[:, pilot], b) / sc[pilot]
    top = [([NAMES[j] for j in sorted(T)], float(Jv)) for Jv, T in rb["top"]]
    J_ref = {"benchmark": float(obj.J([NAMES.index(n) for n in CORE])),
             "asymmetric": float(obj.J([NAMES.index(n) for n in CORE_ASYM])),
             "asymmetric, no offset": float(obj.J([NAMES.index(n) for n in CORE_ASYM if n != "1"]))}
    return dict(coef=coef, pilot=pc, nu_noise=nu_noise, nu_res=nu_res, sigma_hat=sig,
                finished=bool(rb["finished"]), top=top, J_ref=J_ref, rho=float(obj.rho), nu=float(nu),
                gap=float(rb["top"][1][0] - rb["top"][0][0]) if len(rb["top"]) > 1 else None)


def restricted_ls(A, b, names):
    idx = [NAMES.index(n) for n in names]
    An, sc = _column_normalize(A)
    c = np.zeros(A.shape[1])
    c[idx] = _ols(An[:, idx], b) / sc[idx]
    return c


def mstls_fit(A, b):
    An, sc = _column_normalize(A)
    nb = np.linalg.norm(b)
    return mstls(An, b / nb) * nb / sc


def sindy_fit(q, F, win=51):
    """Strong form: Savitzky-Golay derivatives (degree 3), sign from the same velocity, STLSQ-EBIC
    on the same library."""
    qd = savgol_filter(q, win, 3, deriv=1, delta=DT)
    qdd = savgol_filter(q, win, 3, deriv=2, delta=DT)
    s = np.sign(qd)
    z = (q - Q_MID) / Q_HALF
    zd = qd / Q_HALF
    cols = {"D1[q]": qd, "D1[g+]": qd * (qd > 0), "s": s, "1": np.ones_like(q), "F": F,
            "z": z, "z^2": z ** 2, "z^3": z ** 3, "D1[z^2/2]": z * zd, "s*z": s * z}
    e = win
    Ap = np.stack([cols[n] for n in NAMES], 1)[e:-e]
    An, bn, un = _normalize(Ap, qdd[e:-e])
    return stlsq_bic(An, bn) / un


# ------------------------------------------------------------ physical parameters and simulation
def physical(coef):
    c = dict(zip(NAMES, coef))
    if c["F"] == 0:
        return None
    M = 1.0 / c["F"]
    out = dict(M=M, Fv=-c["D1[q]"] * M, Fc=-c["s"] * M, off=-c["1"] * M)
    if c["D1[g+]"] != 0:
        out["Fv_plus"] = -(c["D1[q]"] + c["D1[g+]"]) * M
        out["Fv_minus"] = out["Fv"]
    extra = [n for n in NAMES if n not in CORE_ASYM and c[n] != 0]
    out["extra_terms"] = extra
    return out


def accel_from_coef(coef):
    c = dict(zip(NAMES, coef))

    def acc(q, v, F, k):
        z = (q - Q_MID) / Q_HALF
        sg = np.sign(v)
        a = c["F"] * F + c["1"] + c["s"] * sg + c["D1[q]"] * v + c["D1[g+]"] * v * (v > 0)
        a += c["z"] * z + c["z^2"] * z * z + c["z^3"] * z ** 3 + c["D1[z^2/2]"] * z * v / Q_HALF
        a += c["s*z"] * sg * z
        return a
    return acc


def inverse_beta(coef):
    """Map a selected relation to the IDIM regressor order [M, Fv, Fc, off] for the cross-test
    force reconstruction (only for models without extra terms)."""
    p = physical(coef)
    return None if p is None else np.array([p["M"], p["Fv"], p["Fc"], p["off"]])
