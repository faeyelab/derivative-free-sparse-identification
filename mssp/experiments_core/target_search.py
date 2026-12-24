"""Blind target search: find the coordinates that admit an order-two derivative-free
relation without knowing the connection (test of Theorem 1 when the geometry is unknown).

Dictionary. Every function G that appears inside a D_t^2 atom of the system's library,
deduplicated by its values on the record. Each candidate in turn is the target D_t^2 G;
all other (deduplicated) library columns are regressors.

Fit. Exact best subset with at most s = 4 terms (branch and bound).

Test. A relation that exists leaves a residual made of propagated noise only. The
first-order covariance C of b - A xi is computed from the WENDy linearization at the fitted
coefficients, with the noise level estimated blind (MAD of fourth differences). With
Q = (I - P_S) C (I - P_S), RSS is compared with the Satterthwaite law g chi2_h,
g = tr(Q^2)/tr(Q), h = tr(Q)^2/tr(Q^2). The candidate is accepted when p >= 0.01.
A kinematic near-identity (theta ~ sin theta on the visited range) or a curved direction
leaves a structural floor that does not shrink with the noise, so it is rejected.

Rank. Each accepted candidate defines a relation vector on the unit-scaled D_t^2 columns
(target coefficient ||b||, regressor coefficients -w). The number of independent accepted
relations (singular values of the stacked unit vectors above 0.2) estimates r.

Noise 1e-3, 3e-3, 1e-2 (20 seeds each, independent draws per system and noise level).
Null calibration (cart-pole, true support, 120 draws at 1e-3): median RSS/E 0.98, 95% quantile 1.34,
p < 0.01 in 1.7% of draws. Output: results_core/target_search.json"""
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
import mech_systems as MS  # noqa: E402
from bnb import bnb, default_order  # noqa: E402
from certified import L0Objective  # noqa: E402
from baselib import sigma_hat  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402

DISTRACT = os.environ.get("DISTRACT", "0") == "1"
OUT = os.path.join(os.path.dirname(HERE), "results_core",
                   "target_search_distract.json" if DISTRACT else "target_search.json")


def distractors(d):
    """Generic coordinates built from the observed positions q_c: q^3,
    sin 2q, tanh q, q sin q for each channel and q_c q_e^2, sin(q_c - 2 q_e) for each pair.
    None of them is an affine coordinate of any test system. Each enters as an atom D_t^2 G
    (a candidate target and a regressor) and as a state term G."""
    out = []
    for c in range(d):
        fs = {f"q{c}^3": (lambda c: lambda t, Y, F: Y[:, c] ** 3)(c),
              f"sin 2q{c}": (lambda c: lambda t, Y, F: np.sin(2 * Y[:, c]))(c),
              f"tanh q{c}": (lambda c: lambda t, Y, F: np.tanh(Y[:, c]))(c),
              f"q{c} sin q{c}": (lambda c: lambda t, Y, F: Y[:, c] * np.sin(Y[:, c]))(c)}
        for e in range(d):
            if e != c:
                fs[f"q{c} q{e}^2"] = (lambda c, e: lambda t, Y, F: Y[:, c] * Y[:, e] ** 2)(c, e)
                if c < e:
                    fs[f"sin(q{c}-2q{e})"] = (lambda c, e: lambda t, Y, F: np.sin(Y[:, c] - 2 * Y[:, e]))(c, e)
        for nm, f in fs.items():
            out += [(f"D2[~{nm}]", 2, f), (f"~{nm}", 0, f)]
    return out
SIGMAS = (1e-3, 3e-3, 1e-2)
SEEDS = range(20)
SMAX = 4
ALPHA = 0.01

# expected number of relations from Theorem 1 and the affine coordinates in the dictionary
EXPECT = {
    "cart-pole, friction": dict(r=1, inlib=1, affine="(M+m)x + ml sin(th)"),
    "cart-pole, no friction": dict(r=2, inlib=1, affine="(M+m)x + ml sin(th); w(th) (elliptic, not in dictionary)"),
    "spherical pendulum on a cart": dict(r=1, inlib=1, affine="(M+m)x + ml sin(th)cos(ph)"),
    "double pendulum": dict(r=0, inlib=0, affine="none"),
    "particle, polar coordinates": dict(r=2, inlib=2, affine="r cos(ph), r sin(ph)"),
    "metric diag(1+y^2,1)": dict(r=0, inlib=0, affine="none"),
    "coupled momentum form": dict(r=2, inlib=2, affine="x + a xy, y + a x^2/2"),
}


def library_of(sysd, t, Y, Fin):
    """Union of all non-oracle columns of every target, deduplicated by (order, values)."""
    seen_names, vals, lib = set(), [], []
    for _, (tgt, L, _) in sysd["targets"].items():
        for c in [tgt] + list(L):
            if c[1] is None or c[0] in seen_names:
                continue
            if any(s in c[0] for s in ("oracle", "w(th)", "/h")):
                continue
            seen_names.add(c[0])
            g = np.asarray(c[2](t, Y, Fin), float)
            dup = False
            for (k2, g2) in vals:
                if k2 == c[1] and np.allclose(g, g2, rtol=1e-12, atol=1e-12 * (1 + np.abs(g2).max())):
                    dup = True
                    break
            if dup:
                continue
            vals.append((c[1], g))
            lib.append(c)
    return lib


def best_subset(An, b, smax):
    obj = L0Objective(An, b, nu=1.0, rho=0.0)
    r = bnb(obj, k=smax, kappa0=1e-8, m=1, order=default_order(An, b),
            max_nodes=400_000, time_limit=120)
    return sorted(r["top"][0][1])


def gof(t, Y, L, tg, Fin, An, sc, b, S):
    w = np.linalg.lstsq(An[:, S], b, rcond=None)[0]
    res = b - An[:, S] @ w
    rss = float(res @ res)
    xi = np.zeros(An.shape[1])
    xi[S] = w / sc[S]
    sh = [sigma_hat(Y[:, c]) for c in range(Y.shape[1])]
    C = MS.residual_cov(t, Y, L, tg, Fin, xi, sh)
    Q_ = An[:, S]
    Pm = Q_ @ np.linalg.pinv(Q_)
    IP = np.eye(len(b)) - Pm
    Q = IP @ C @ IP
    tr1 = float(np.trace(Q))
    tr2 = float(np.sum(Q * Q))
    g, h = tr2 / tr1, tr1 ** 2 / tr2
    p = float(chi2.sf(rss / g, h))
    return dict(rel=float(np.sqrt(rss) / np.linalg.norm(b)), ratio=rss / tr1, p=p, w=w)


def main():
    out = {}
    makers = {"cart-pole, friction": lambda: MS.cartpole(True),
              "cart-pole, no friction": lambda: MS.cartpole(False),
              "spherical pendulum on a cart": MS.spherical_on_cart,
              "double pendulum": MS.double_pendulum,
              "particle, polar coordinates": MS.polar_particle,
              "metric diag(1+y^2,1)": MS.curved_diag,
              "coupled momentum form": MS.coupled_momentum}
    shard = os.environ.get("BASE_SHARD")
    for si, (name, mk) in enumerate(makers.items()):
        if shard is not None and si != int(shard):
            continue
        sysd = mk()
        t, Y0, Fin = sysd["t"], sysd["Y"], sysd["F"]
        lib = library_of(sysd, t, Y0, Fin)
        if DISTRACT:
            def unit(c):   # centered, unit-norm values: duplicates up to scale and offset
                g = np.asarray(c[2](t, Y0, Fin), float)
                g = g - g.mean()
                return g / max(np.linalg.norm(g), 1e-300)
            vals = [(c[1], unit(c)) for c in lib]
            for c in distractors(Y0.shape[1]):
                g = unit(c)
                if not any(k2 == c[1] and abs(float(g @ g2)) > 1 - 1e-10 for k2, g2 in vals):
                    vals.append((c[1], g))
                    lib.append(c)
        cands = [c for c in lib if c[1] == 2]
        d2names = [c[0] for c in cands]
        rec = dict(expect=EXPECT[name], candidates=d2names, runs={})
        # noise-free floors (quadrature level for true relations)
        fl0 = {}
        for tg in cands:
            L = [c for c in lib if c[0] != tg[0]]
            A, b = MS.design(t, Y0, L, tg, Fin)
            An, _ = _column_normalize(A)
            S = best_subset(An, b, SMAX)
            w = np.linalg.lstsq(An[:, S], b, rcond=None)[0]
            fl0[tg[0]] = float(np.linalg.norm(b - An[:, S] @ w) / np.linalg.norm(b))
        rec["floor0"] = fl0
        for gi, sig in enumerate(SIGMAS):
            per_seed = []
            for seed in SEEDS:
                rng = np.random.default_rng([si, gi, seed])
                Y = Y0 + sig * Y0.std(0)[None, :] * rng.standard_normal(Y0.shape)
                rows, vecs = {}, []
                for tg in cands:
                    L = [c for c in lib if c[0] != tg[0]]
                    A, b = MS.design(t, Y, L, tg, Fin)
                    An, sc = _column_normalize(A)
                    S = best_subset(An, b, SMAX)
                    st = gof(t, Y, L, tg, Fin, An, sc, b, S)
                    names = [c[0] for c in L]
                    acc = st["p"] >= ALPHA
                    rows[tg[0]] = dict(rel=st["rel"], ratio=st["ratio"], p=st["p"], accept=bool(acc),
                                       support=[names[j] for j in S])
                    if acc:
                        v = np.zeros(len(d2names))
                        v[d2names.index(tg[0])] = np.linalg.norm(b)
                        for j, wj in zip(S, st["w"]):
                            if names[j] in d2names:
                                v[d2names.index(names[j])] = -wj
                        vecs.append(v / np.linalg.norm(v))
                if vecs:
                    sv = np.linalg.svd(np.array(vecs), compute_uv=False)
                    rank = int((sv > 0.2).sum())
                else:
                    rank = 0
                per_seed.append(dict(rank=rank, cands=rows))
                print(name, sig, seed, "rank", rank, "accepted",
                      [k for k, v in rows.items() if v["accept"]], flush=True)
            rec["runs"][str(sig)] = per_seed
        out[name] = rec
    dst = OUT if shard is None else OUT.replace(".json", f"_s{shard}.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
