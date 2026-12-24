"""Conditions of Theorem 2 (support recovery on the observed, noisy weak-form design).

Scale: columns of the observed design have unit norm; the clean design A uses the same
column scale, so E = A_obs - A is the design error and xi* is expressed in that scale.

Realized design-noise quantities (assumption B3):
    eta  >= max_{|V|<=k} ||E_V||      (Frobenius bound over the k largest columns)
    chi  = max_j |<E_j, rho~>|        (alignment of design noise with the residual)
    beta = ||rho~ - q - rho_lin||     (second-order remainder)
Gaussian quantities (event of probability >= 1 - delta):
    nu_lib = lambda_max of the first-order residual covariance C on span(A)
    phi(m, u) = m + 2 sqrt(m u) + 2 u
Perturbation (Lemma P):  ||(P~_V - P_V) rho~|| <= Delta_k = (th'' p_k + gamma)/(1 - th''),
    th'' = eta/sqrt(kappa0) + eta/sqrt(kappa_x), kappa_x = (sqrt(kappa0) - eta)^2,
    gamma = sqrt(k) chi / sqrt(kappa_x),  p_k = sqrt(nu_lib phi(k,u')) + q_A + beta.
(C1) for a = 1..k-s:  (pi_a + 2 Delta_k)^2 < 2 nu a rho_lo,
     pi_a = sqrt(nu_lib phi(a, u_a)) + q_A + beta, u_a = a (1 + log P) + log(4/delta).
(C2) for every S in the search space missing b' >= 1 true terms and holding a junk
     terms:  Sep(S) = ||(I - P_S) A xi*||^2 > tau(a, b'), where
     tau = (zeta + c1 + sqrt(c1^2 + 2 zeta c1 + D))^2 when the root is real, else 0,
     D = 2 c2 + kap_a - 2 nu (a rho_lo - b' rho_hi),
     kap_a = pi_a^2 + 4 Delta_k p_k + Delta_k^2 (pi_0 = 0),
     c1 = sqrt(2 nu_lib u'') + q_A + beta, c2 = ||A xi*|| Delta_k + ||xi*||_1 (chi + eta pt_k),
     pt_k = (p_k + gamma)/(1 - th''), zeta = th'' ||A xi*|| + eta ||xi*||_2,
     u' = k log(P+1) + log(4/delta), u'' = k log(P+1) + log(8/delta).
(C2) is checked exactly by a decision branch and bound for every missing set T and size a.
"""
from __future__ import annotations

import itertools

import numpy as np

from bnb import bnb, default_order, lam_min
from certified import L0Objective, restricted_variance


def phi(m, u):
    return m + 2.0 * np.sqrt(m * u) + 2.0 * u


def theory_base(Ac, bc, An, b, xin, sup, C, rho_lin, k):
    """Quantities independent of the criterion (nu, rho)."""
    P = An.shape[1]
    nu_lib = restricted_variance(C, Ac)
    rho_t = b - An @ xin
    q = bc - Ac @ xin
    Delta = rho_t - q - rho_lin
    E = An - Ac
    cn = np.linalg.norm(E, axis=0)
    eta = float(np.sqrt(np.sum(np.sort(cn)[::-1][:k] ** 2)))
    chi = float(np.max(np.abs(E.T @ rho_t)))
    U, sv, _ = np.linalg.svd(Ac, full_matrices=False)
    U = U[:, sv > 1e-10 * sv[0]]
    return dict(P=P, s=int(sup.sum()), nu_lib=nu_lib, eta=eta, eta1=float(cn.max()),
                eta_true=float(np.linalg.norm(E[:, sup], 2)), chi=chi,
                beta=float(np.linalg.norm(Delta)), qA=float(np.linalg.norm(U.T @ q)),
                normAx=float(np.linalg.norm(Ac @ xin)), xi1=float(np.abs(xin).sum()),
                xi2=float(np.linalg.norm(xin)),
                _Ac=Ac, _An=An, _b=b, _xin=xin, _sup=sup)


def check_conditions(base, nu, rho_lo, rho_hi=None, k=10, kappa0=1e-3, delta=0.1,
                     time_limit=60.0):
    rho_hi = rho_lo if rho_hi is None else rho_hi
    P, s, nu_lib = base["P"], base["s"], base["nu_lib"]
    eta, chi, beta, qA = base["eta"], base["chi"], base["beta"], base["qA"]
    out = dict(eta=eta, chi=chi, beta=beta, qA=qA, nu_lib=nu_lib, nu_ratio=nu / nu_lib)
    if eta >= np.sqrt(kappa0):
        out.update(c1_ok=False, c2_ok=False, why="eta >= sqrt(kappa0)")
        return out
    kx = (np.sqrt(kappa0) - eta) ** 2
    th2 = eta / np.sqrt(kappa0) + eta / np.sqrt(kx)
    if th2 >= 1:
        out.update(c1_ok=False, c2_ok=False, th2=th2, why="theta'' >= 1")
        return out
    gamma = np.sqrt(k) * chi / np.sqrt(kx)
    up = k * np.log(P + 1) + np.log(4 / delta)
    upp = k * np.log(P + 1) + np.log(8 / delta)
    pk = np.sqrt(nu_lib * phi(k, up)) + qA + beta
    Dk = (th2 * pk + gamma) / (1 - th2)
    ptk = (pk + gamma) / (1 - th2)

    def pi_a(a):
        if a == 0:
            return 0.0
        ua = a * (1 + np.log(P)) + np.log(4 / delta)
        return np.sqrt(nu_lib * phi(a, ua)) + qA + beta

    # (C1)
    ratios = [2 * nu * a * rho_lo / (pi_a(a) + 2 * Dk) ** 2 for a in range(1, k - s + 1)]
    c1 = min(ratios) if ratios else np.inf
    out.update(th2=th2, gamma=gamma, Dk=Dk, pk=pk, c1_ratio=float(c1), c1_ok=bool(c1 > 1))
    # (C2)
    c1c = np.sqrt(2 * nu_lib * upp) + qA + beta
    c2c = base["normAx"] * Dk + base["xi1"] * (chi + eta * ptk)
    zeta = th2 * base["normAx"] + eta * base["xi2"]
    out.update(c1c=c1c, c2c=c2c, zeta=zeta)

    def tau(a, bp):
        kap = pi_a(a) ** 2 + 4 * Dk * pk + Dk ** 2
        D = 2 * c2c + kap - 2 * nu * (a * rho_lo - bp * rho_hi)
        disc = c1c ** 2 + 2 * zeta * c1c + D
        if disc < 0:
            return 0.0
        return (zeta + c1c + np.sqrt(disc)) ** 2

    Ac, An, xin, sup = base["_Ac"], base["_An"], base["_xin"], base["_sup"]
    Gobs = An.T @ An
    target = Ac @ xin
    S_idx = list(np.where(sup)[0])
    junk = [j for j in range(P) if not sup[j]]
    viol = None
    unfinished = 0
    for bp in range(1, s + 1):
        for T in itertools.combinations(S_idx, bp):
            keep = [j for j in S_idx if j not in T]
            if keep:
                Ak = Ac[:, keep]
                Pk = Ak @ np.linalg.pinv(Ak)
                rT = target - Pk @ target
                Z = Ac[:, junk] - Pk @ Ac[:, junk]
            else:
                rT, Z = target.copy(), Ac[:, junk].copy()
            amax = k - len(keep)
            for a in range(0, amax + 1):
                th = tau(a, bp)
                if th <= 0:
                    continue
                if a == 0:
                    if float(rT @ rT) < th and (not keep or lam_min(Gobs, keep) >= kappa0):
                        viol = dict(T=[int(x) for x in T], a=0, sep=float(rT @ rT), tau=th)
                        break
                    continue
                zn = np.linalg.norm(Z, axis=0)
                ok = zn > 1e-12
                cols = [junk[i] for i in range(len(junk)) if ok[i]]
                Zs = Z[:, ok]
                obj = L0Objective(Zs, rT, nu=0.5, rho=0.0)

                def feas(Fidx, keep=keep, cols=cols):
                    idx = keep + [cols[i] for i in Fidx]
                    return len(idx) <= 1 or lam_min(Gobs, idx) >= kappa0
                r = bnb(obj, k=a, m=1, order=default_order(Zs, rT + 1e-15), cutoff=th,
                        feasible=feas, max_nodes=200_000, time_limit=time_limit)
                if not r["finished"]:
                    unfinished += 1
                    if r["open_lb"] < th:
                        viol = dict(T=[int(x) for x in T], a=a, sep=None, tau=th,
                                    unresolved=True)
                        break
                if r["top"] and r["top"][0][0] < th:
                    viol = dict(T=[int(x) for x in T], a=a, sep=float(r["top"][0][0]), tau=th)
                    break
            if viol:
                break
        if viol:
            break
    out.update(c2_ok=viol is None, c2_violation=viol, c2_unfinished=unfinished)
    return out
