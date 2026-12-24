"""Data for Fig. 2: the CWS pipeline run on the measured Silverbox record.

Saves, from the same code path as silverbox.py (half-widths chosen there on validation):
  * a 0.3 s stretch of the training record (output y, input u) and one bump test function
    per half-width, centered in it;
  * the weak-form design: target b and the unit-norm columns of A~ for the rows whose test
    functions lie in that stretch (smallest half-width);
  * the noise model (sigma-hat, nu-hat, its two parts) and the penalty rho;
  * the exact search: the smallest RSS for every support size s = 1..8 (branch and bound),
    the criterion J(s) = RSS/(2 nu-hat) + rho s, the pilot's size and J, the certified optimum
    and the gap to the runner-up;
  * free-run simulations of the CWS and linear models on the full arrow test record.
Output: results_core/fig2_silverbox.npz and fig2_silverbox.json"""
import json
import os

import numpy as np

import silverbox as SB
from silverbox import (weak_design, cws, NAMES, LINEAR, restricted_ls, simulate, DT,
                       _column_normalize, L0Objective, rho_required, bnb, default_order)

OUT = os.path.join(os.path.dirname(SB.OUT), "fig2_silverbox")


def main():
    d = SB.load()
    y, u, tr = d["y"], d["u"], d["train"]
    W = tuple(json.load(open(SB.OUT))["choice"]["CWS"])
    A, b, Ws = weak_design(y[tr], u[tr], W)
    r = cws(A, b, Ws, y[tr], u[tr])
    An, sc = _column_normalize(A)
    P = An.shape[1]
    nu = max(r["nu_noise"], r["nu_res"])
    rho = 2.0 * rho_required(P, 8, 0.1)

    # exact search: best RSS for each support size, then J(s)
    rss_s, sup_s = [], []
    for s in range(1, 9):
        obj0 = L0Objective(An, b, nu=0.5, rho=0.0)
        rb = bnb(obj0, k=s, kappa0=1e-3, m=1, order=default_order(An, b), time_limit=300)
        S = sorted(rb["top"][0][1])
        rss_s.append(float(obj0.rss(S)))
        sup_s.append([NAMES[j] for j in S])
    J_s = [rs / (2 * nu) + rho * (i + 1) for i, rs in enumerate(rss_s)]
    obj = L0Objective(An, b, nu, rho)
    rb = bnb(obj, k=8, kappa0=1e-3, m=3, order=default_order(An, b), time_limit=300)
    opt = sorted(rb["top"][0][1])
    pil = [j for j in range(P) if r["pilot"][j] != 0]
    J_pilot = float(obj.rss(pil)) / (2 * nu) + rho * len(pil)

    # record stretch and test functions (training record, 0.3 s)
    i0 = tr[0] + 20000
    n = int(round(0.3 / DT))
    seg = np.arange(i0, i0 + n)
    tt = (seg - seg[0]) * DT
    c = n // 2
    psi = {}
    for m in W:
        z = (np.arange(n) - c) / m
        psi[m] = np.where(np.abs(z) < 1, (1 - z ** 2) ** 4, 0.0)

    # design rows whose (smallest-width) test functions lie inside the stretch
    m0 = W[0]
    step = max(int(round(0.4 * m0)), 1)
    centers = np.arange(m0, tr.size - m0, step)
    rows = np.where((centers - m0 >= i0 - tr[0]) & (centers + m0 < i0 - tr[0] + n))[0]
    Ad = An[rows]
    bd = b[rows] / np.linalg.norm(b)

    # simulations on the arrow test record
    ia = d["arrow"]
    ya, ua = y[ia], u[ia]
    v0 = (ya[1] - ya[0]) / DT
    sim_cws = simulate(r["coef"], ya[0], v0, ua)
    # the linear model of the Silverbox table (its own validated widths), from silverbox.json
    tab = json.load(open(SB.OUT))["models"]["linear second order"]["terms"]
    c_lin = np.array([tab.get(nm, 0.0) for nm in NAMES])
    sim_lin = simulate(c_lin, ya[0], v0, ua)
    tab_s = json.load(open(SB.OUT))["models"]["SINDy (strong form)"]["terms"]
    sim_sindy = simulate(np.array([tab_s.get(nm, 0.0) for nm in NAMES]), ya[0], v0, ua)
    e = lambda sim: float(1e3 * np.sqrt(np.mean((sim[SB.INIT:] - ya[SB.INIT:]) ** 2)))

    np.savez_compressed(OUT + ".npz", tt=tt, yseg=y[seg], useg=u[seg],
                        psi=np.stack([psi[m] for m in W]), widths=np.array(W),
                        Ad=Ad, bd=bd, ya=ya, ua=ua, sim_cws=sim_cws, sim_lin=sim_lin,
                        sim_sindy=sim_sindy, n_noex=len(d["arrow_noex"]))
    info = dict(widths=list(W), names=NAMES, sigma_hat=r["sigma_hat"], nu=nu,
                nu_noise=r["nu_noise"], nu_res=r["nu_res"], rho=rho, rss_s=rss_s, J_s=J_s,
                sup_s=sup_s, opt=[NAMES[j] for j in opt], J_opt=float(rb["top"][0][0]),
                gap=float(rb["top"][1][0] - rb["top"][0][0]), finished=bool(rb["finished"]),
                pilot=[NAMES[j] for j in pil], J_pilot=J_pilot,
                coef={nm: float(v) for nm, v in zip(NAMES, r["coef"]) if v != 0},
                coef_lin={nm: float(v) for nm, v in zip(NAMES, c_lin) if v != 0},
                n_rows=int(An.shape[0]), n_train=int(tr.size),
                rmse_cws=e(sim_cws), rmse_lin=e(sim_lin), rmse_sindy=e(sim_sindy))
    json.dump(info, open(OUT + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("sup_s",)}, indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
