"""Theorem 2 conditions, size-resolved form (supersedes theory2.check_conditions).

Unit-norm columns of the observed design A~; clean design A in the same scale; E = A~ - A.
Realized design-noise quantities (assumption B3):
    eta_m >= max_{|V| = m} ||E_V||  (Frobenius bound over the m largest columns)
    chi   = max_j |<E_j, rho~>|,     beta = ||rho~ - q - rho_lin||.
Event (probability >= 1 - delta), sizes m = 1..k handled by separate unions:
    (E1) ||Pi_F rho_lin||^2 <= nu_lib phi(a, u_a),    u_a = a(1 + log P) + log(4/delta)
         for all junk sets F, |F| = a, Pi_F = P_{S* u F} - P_{S*} (clean);
    (E2) ||P_V rho_lin||^2 <= nu_lib phi(m, u'_m),    u'_m = m log(P+1) + log(4k/delta)
         for all |V| = m;
    (E3) |<w_S, rho_lin>| <= sqrt(2 nu_lib Sep(S) u''_m), u''_m = m log(P+1) + log(8k/delta)
         for all |S| = m, w_S = (I - P_S) A xi*.
Perturbation (Lemma P): for V in the search space with |V| = m,
    ||(P~_V - P_V) rho~|| <= Delta_m = (th_m p_m + gamma_m) / (1 - th_m),
    th_m = eta_m/sqrt(kappa0) + eta_m/sqrt(kx_m), kx_m = (sqrt(kappa0) - eta_m)^2,
    gamma_m = sqrt(m) chi / sqrt(kx_m), p_m = sqrt(nu_lib phi(m,u'_m)) + q_A + beta.
(C1) for a = 1..k-s:  (pi_a + Delta_{s+a} + Delta_s)^2 < 2 nu a rho_lo,
     pi_a = sqrt(nu_lib phi(a,u_a)) + q_A + beta.
(C2) for every S in the search space missing T (|T| = b' >= 1) true terms and holding a
     junk terms (m = s - b' + a): the observed separation Sep~(S) = ||(I - P~_S) A~ xi*||^2
     exceeds tau_m(a, b') = (c1_m + sqrt(c1_m^2 + D))^2 (0 when c1_m^2 + D < 0), with
     D = 2 zeta_m c1_m + 2 c2_m + kap - 2 nu (a rho_lo - b' rho_hi),
     kap = pi_a^2 + 2 Delta_m p_m + Delta_m^2 + 2 Delta_s p_s   (pi_0 = 0),
     c1_m = sqrt(2 nu_lib u''_m) + q_A + beta,
     c2_m = ||A xi*|| Delta_m + ||xi*||_1 (chi + eta_m pt_m),  pt_m = (p_m + gamma_m)/(1 - th_m),
     zeta_m = th_m ||A xi*|| + eta_s ||xi*||_2.
Checked exactly by a decision branch and bound on the observed design for each (T, a)."""
from __future__ import annotations

import itertools

import numpy as np

from bnb import bnb, default_order, lam_min
from certified import L0Objective, restricted_variance


def phi(m, u):
    return m + 2.0 * np.sqrt(m * u) + 2.0 * u


def theory_base(Ac, bc, An, b, xin, sup, C, rho_lin, k):
    P = An.shape[1]
    nu_lib = restricted_variance(C, Ac)
    rho_t = b - An @ xin
    q = bc - Ac @ xin
    Delta = rho_t - q - rho_lin
    E = An - Ac
    cn2 = np.sort(np.linalg.norm(E, axis=0) ** 2)[::-1]
    eta_m = [float(np.sqrt(cn2[:m].sum())) for m in range(0, k + 1)]
    U, sv, _ = np.linalg.svd(Ac, full_matrices=False)
    U = U[:, sv > 1e-10 * sv[0]]
    return dict(P=P, s=int(sup.sum()), nu_lib=nu_lib, eta_m=eta_m,
                eta_true=float(np.linalg.norm(E[:, sup], 2)),
                chi=float(np.max(np.abs(E.T @ rho_t))),
                beta=float(np.linalg.norm(Delta)), qA=float(np.linalg.norm(U.T @ q)),
                normAx=float(np.linalg.norm(Ac @ xin)), xi1=float(np.abs(xin).sum()),
                xi2=float(np.linalg.norm(xin)),
                _An=An, _xin=xin, _sup=sup)


def check_conditions(base, nu, rho_lo, rho_hi=None, k=8, kappa0=1e-3, delta=0.1,
                     time_limit=30.0, need_c2=True):
    rho_hi = rho_lo if rho_hi is None else rho_hi
    P, s, nu_lib = base["P"], base["s"], base["nu_lib"]
    chi, beta, qA = base["chi"], base["beta"], base["qA"]
    out = dict(nu_ratio=nu / nu_lib, chi=chi, beta=beta, qA=qA)
    if s > k:
        out.update(c1_ok=False, c2_ok=False, why="s > k")
        return out
    th, gam, pm, Dm, ptm = {}, {}, {}, {}, {}
    for m in range(1, k + 1):
        eta = base["eta_m"][m]
        if eta >= np.sqrt(kappa0):
            th[m] = np.inf
            continue
        kx = (np.sqrt(kappa0) - eta) ** 2
        th[m] = eta / np.sqrt(kappa0) + eta / np.sqrt(kx)
        gam[m] = np.sqrt(m) * chi / np.sqrt(kx)
        up = m * np.log(P + 1) + np.log(4 * k / delta)
        pm[m] = np.sqrt(nu_lib * phi(m, up)) + qA + beta
        if th[m] < 1:
            Dm[m] = (th[m] * pm[m] + gam[m]) / (1 - th[m])
            ptm[m] = (pm[m] + gam[m]) / (1 - th[m])
        else:
            Dm[m] = np.inf
            ptm[m] = np.inf
    pm[0], Dm[0] = 0.0, 0.0

    def pi_a(a):
        if a == 0:
            return 0.0
        ua = a * (1 + np.log(P)) + np.log(4 / delta)
        return np.sqrt(nu_lib * phi(a, ua)) + qA + beta

    # (C1)
    ratios = []
    for a in range(1, k - s + 1):
        d = Dm.get(s + a, np.inf) + Dm.get(s, np.inf)
        ratios.append(2 * nu * a * rho_lo / (pi_a(a) + d) ** 2 if np.isfinite(d) else 0.0)
    c1 = min(ratios) if ratios else np.inf
    out.update(c1_ratio=float(c1), c1_ok=bool(c1 > 1), th_s=float(th.get(s, np.inf)),
               D_s=float(Dm.get(s, np.inf)))
    if not need_c2:
        return out
    An, xin, sup = base["_An"], base["_xin"], base["_sup"]
    G = An.T @ An
    target = An @ xin
    S_idx = list(np.where(sup)[0])
    junk = [j for j in range(P) if not sup[j]]
    viol, unfinished = None, 0
    for bp in range(1, s + 1):
        for T in itertools.combinations(S_idx, bp):
            keep = [j for j in S_idx if j not in T]
            if keep:
                Ak = An[:, keep]
                Pk = Ak @ np.linalg.pinv(Ak)
                rT = target - Pk @ target
                Z = An[:, junk] - Pk @ An[:, junk]
            else:
                rT, Z = target.copy(), An[:, junk].copy()
            for a in range(0, k - len(keep) + 1):
                m = len(keep) + a
                if m == 0:
                    # S = empty set: <A~xi*, rho~> = <A~xi*, P~_{S*} rho~> <= sqrt(Sep~)(p_s + D_s)
                    # and the capture difference is <= 0, so Sep~ > tau suffices with
                    sep = float(rT @ rT)
                    c1m = pm[s] + Dm[s]
                    tau_v = (c1m + np.sqrt(c1m ** 2 + 2 * nu * bp * rho_hi)) ** 2
                    if sep <= tau_v:
                        viol = dict(T=[int(x) for x in T], a=0, sep=sep, tau=tau_v)
                        break
                    continue
                if not np.isfinite(Dm.get(m, np.inf)) or not np.isfinite(Dm.get(s, np.inf)):
                    viol = dict(T=[int(x) for x in T], a=a, why="perturbation unbounded")
                    break
                upp = m * np.log(P + 1) + np.log(8 * k / delta)
                c1m = np.sqrt(2 * nu_lib * upp) + qA + beta
                c2m = base["normAx"] * Dm[m] + base["xi1"] * (chi + base["eta_m"][m] * ptm[m])
                zeta = th[m] * base["normAx"] + base["eta_m"][s] * base["xi2"]
                kap = pi_a(a) ** 2 + 2 * Dm[m] * pm[m] + Dm[m] ** 2 + 2 * Dm[s] * pm[s]
                D = 2 * zeta * c1m + 2 * c2m + kap - 2 * nu * (a * rho_lo - bp * rho_hi)
                disc = c1m ** 2 + D
                if disc < 0:
                    continue
                tau_v = (c1m + np.sqrt(disc)) ** 2
                if a == 0:
                    sep = float(rT @ rT)
                    if sep <= tau_v:
                        viol = dict(T=[int(x) for x in T], a=0, sep=sep, tau=tau_v)
                        break
                    continue
                zn = np.linalg.norm(Z, axis=0)
                ok = zn > 1e-12
                cols = [junk[i] for i in range(len(junk)) if ok[i]]
                Zs = Z[:, ok]
                obj = L0Objective(Zs, rT, nu=0.5, rho=0.0)

                def feas(Fidx, keep=keep, cols=cols):
                    idx = keep + [cols[i] for i in Fidx]
                    return len(idx) <= 1 or lam_min(G, idx) >= kappa0
                r = bnb(obj, k=a, m=1, order=default_order(Zs, rT + 1e-15), cutoff=tau_v,
                        feasible=feas, max_nodes=200_000, time_limit=time_limit)
                if not r["finished"]:
                    unfinished += 1
                    if r["open_lb"] < tau_v:
                        viol = dict(T=[int(x) for x in T], a=a, tau=tau_v, unresolved=True)
                        break
                if r["top"] and r["top"][0][0] <= tau_v:
                    viol = dict(T=[int(x) for x in T], a=a, sep=float(r["top"][0][0]), tau=tau_v)
                    break
            if viol:
                break
        if viol:
            break
    out.update(c2_ok=viol is None, c2_violation=viol, c2_unfinished=unfinished)
    return out
