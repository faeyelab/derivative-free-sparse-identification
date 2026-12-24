"""EMPS study, part 3: the benchmark's other estimators and wider tuning grids.

* IDIM-IV: instrumental-variable IDIM. The instruments are the regressors of the closed-loop
  simulation of the previous estimate, filtered like the measured ones; iterated from IDIM-LS
  (Janot, Vandanjon, Gautier 2014). Cut-off tuned on the split, both friction models.
* DIDIM: closed-loop output-error identification (Gautier, Janot, Vandanjon 2013). The regressors are
  computed from the closed-loop simulation driven by the reference, and the parameters are refitted
  on the measured force until they stop changing. DIDIM uses no measured position, so the added
  position noise cannot change it. It is run once, on the clean record.
* Wider grids: the weak forms (CWS, MSTLS) chose the widest half-width set and IDIM-LS the lowest
  cut-off at the highest noise in emps_noise*.py. Here the weak forms tune over the four old sets and
  two wider ones, and IDIM-LS (raw-force and matched-filter variants) over cut-offs from 1 to 100 Hz.
* At sigma = 0 the closed-loop forces simulated on the cross-test record are saved for every model of
  emps_main.json and for the models fitted here, for a block bootstrap of the error differences.

Noise draws, tuning split and scoring are those of emps_noise.py (same seeds, same random numbers).
Output: results_mssp/emps_extra.jsonl (resume-safe), results_mssp/emps_clean_valsim.npz.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402
from emps_main import ctv_general, split_force_error, sim_errors  # noqa: E402
from emps_noise import SIGMAS, SEEDS, idim_coef  # noqa: E402
from emps_noise_matched import idim_matched  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_extra.jsonl")
NPZ = os.path.join(ROOT, "results_mssp", "emps_clean_valsim.npz")
WIDTHS_EXT = list(W.WIDTHS) + [(80, 160, 320), (100, 200, 400)]
CUT_EXT = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)
CUT_IV = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
IV_ITERS = 5
DIDIM_ITERS = 15


def regressors(qf, dq, ddq, asym):
    sg = np.sign(dq)
    if asym:
        op, om = (1 + sg) / 2, (1 - sg) / 2
        return np.stack([ddq, dq * op, sg * op, dq * om, sg * om], 1)
    return np.stack([ddq, dq, sg, np.ones_like(dq)], 1)


def decim_cols(X):
    r = L.ndecim()
    return np.stack([L.decimate_matlab(X[:, j], r) for j in range(X.shape[1])], 1)


def sim_states(beta, asym, d):
    sim = L.simulate_closed_loop(d, W.accel_from_coef(idim_coef(beta, asym)))
    return sim


def idim_iv(q, F, fc, asym, d, n_use):
    """IDIM-IV on the first n_use samples of record d (positions q, force F). Returns beta."""
    qq, FF = q[:n_use], F[:n_use]
    sl = slice(L.N_BORDER - 1, None)
    qf, dq, ddq = L.bandpass(qq, fc)
    X = decim_cols(regressors(qf[sl], dq[sl], ddq[sl], asym))
    y = L.decimate_matlab(FF[sl], L.ndecim())
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(IV_ITERS):
        sim = sim_states(beta, asym, d)
        if not np.all(np.isfinite(sim["q"])):
            break
        zf, zdq, zddq = L.bandpass(sim["q"][:n_use], fc)
        Z = decim_cols(regressors(zf[sl], zdq[sl], zddq[sl], asym))
        G = Z.T @ X
        if not np.all(np.isfinite(G)) or np.linalg.cond(G) > 1e12:
            break  # degenerate instruments (simulation left the operating range): keep the last estimate
        new = np.linalg.solve(G, Z.T @ y)
        done = np.max(np.abs(new - beta) / np.maximum(np.abs(beta), 1e-9)) < 1e-5
        beta = new
        if done:
            break
    return beta


def didim(F, asym, d, beta0):
    """DIDIM: refit on the measured force with regressors from the closed-loop simulation."""
    sl = slice(L.N_BORDER - 1, None)
    y = L.decimate_matlab(F[sl], L.ndecim())
    beta, hist = beta0.copy(), []
    for _ in range(DIDIM_ITERS):
        sim = sim_states(beta, asym, d)
        X = decim_cols(regressors(sim["q"][sl], sim["dq"][sl], sim["ddq"][sl], asym))
        new = np.linalg.lstsq(X, y, rcond=None)[0]
        step = float(np.max(np.abs(new - beta) / np.maximum(np.abs(beta), 1e-9)))
        hist.append(step)
        beta = new
        if step < 1e-6:
            break
    return beta, hist


def one(task):
    sigma, seed = task
    t0 = time.time()
    est, val = L.load("est"), L.load("val")
    rng = np.random.default_rng(1000 * seed + int(round(1e7 * sigma)))  # same draw as emps_noise.py
    q = est["qm"] + sigma * rng.standard_normal(est["qm"].size)
    F = est["F"]
    N = q.size
    n_fit = int(0.75 * N)
    fi = np.arange(n_fit)
    s, gp, tps = W.switching_signals(q)
    sf, gpf, _ = W.switching_signals(q[fi])
    rec = dict(sigma=sigma, seed=seed, n_turning=int(tps.size), methods={}, split={})
    valsim = {}

    def score(name, coef, tuned):
        r = dict(tuned=tuned, terms={n: float(x) for n, x in zip(W.NAMES, coef) if x != 0})
        ph = W.physical(coef)
        r["physical"] = None if ph is None else {k: v for k, v in ph.items() if k != "extra_terms"}
        if ph is not None:
            errs, sim = sim_errors(coef, val)
            r["sim_val_F"] = errs["F"]
            if sigma == 0:
                valsim[name] = val["gtau"] * sim["vir"]
        else:
            r["sim_val_F"] = float("inf")
        r["ctv_val"] = ctv_general(coef, val)
        rec["methods"][name] = r

    # weak forms on the wider grid
    weak = {"CWS": lambda A, b, Ws: W.cws(A, b, Ws, q, F, s, gp)["coef"],
            "MSTLS (WSINDy)": lambda A, b, Ws: W.mstls_fit(A, b)}
    weak_split = {"CWS": lambda A, b, Ws: W.cws(A, b, Ws, q[fi], F[fi], sf, gpf)["coef"],
                  "MSTLS (WSINDy)": lambda A, b, Ws: W.mstls_fit(A, b)}
    designs = {wd: W.weak_design(q[fi], F[fi], sf, gpf, wd) for wd in WIDTHS_EXT}
    for name in weak:
        errs = {}
        for wd in WIDTHS_EXT:
            A, b, Ws = designs[wd]
            c = weak_split[name](A, b, Ws)
            errs[str(wd)] = split_force_error(c, est, n_fit) if c[W.NAMES.index("F")] != 0 \
                else float("inf")
        best = min(WIDTHS_EXT, key=lambda wd: errs[str(wd)])
        rec["split"][name + ", wide grid"] = errs
        A, b, Ws = W.weak_design(q, F, s, gp, best)
        score(name + ", wide grid", weak[name](A, b, Ws), list(best))

    # IDIM-LS (raw force) and matched filter on the wider cut-off grid
    for asym in (False, True):
        tag = "IDIM-LS" + (", asymmetric" if asym else "")
        for variant in ("tuned", "matched filter"):
            errs = {}
            for fc in CUT_EXT:
                bb = L.idim_ls(q[fi], F[fi], fc, asym)["beta"] if variant == "tuned" \
                    else idim_matched(q[fi], F[fi], fc, asym)
                errs[fc] = split_force_error(idim_coef(bb, asym), est, n_fit)
            fc = min(CUT_EXT, key=lambda c: errs[c])
            rec["split"][f"{tag}, {variant}, wide grid"] = {str(k): v for k, v in errs.items()}
            bb = L.idim_ls(q, F, fc, asym)["beta"] if variant == "tuned" \
                else idim_matched(q, F, fc, asym)
            score(f"{tag}, {variant}, wide grid", idim_coef(bb, asym), fc)

    # IDIM-IV with tuned cut-off
    for asym in (False, True):
        tag = "IDIM-IV" + (", asymmetric" if asym else "")
        errs = {}
        for fc in CUT_IV:
            bb = idim_iv(q, F, fc, asym, est, n_fit)
            try:
                errs[fc] = split_force_error(idim_coef(bb, asym), est, n_fit)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                errs[fc] = float("inf")
        fc = min(CUT_IV, key=lambda c: errs[c])
        rec["split"][tag] = {str(k): v for k, v in errs.items()}
        score(tag + " (tuned)", idim_coef(idim_iv(q, F, fc, asym, est, N), asym), fc)

    # DIDIM (independent of the position record) and the saved clean simulations
    if sigma == 0:
        for asym in (False, True):
            tag = "DIDIM" + (", asymmetric" if asym else "")
            b0 = L.idim_ls(q, F, 100.0, asym)["beta"]
            bb, hist = didim(F, asym, est, b0)
            rec.setdefault("didim_steps", {})[tag] = hist
            rec.setdefault("didim_beta", {})[tag] = [float(x) for x in bb]
            score(tag, idim_coef(bb, asym), None)
        main = json.load(open(os.path.join(ROOT, "results_mssp", "emps_main.json")))
        for name, m in main["models"].items():
            if "terms" in m:
                coef = np.array([m["terms"].get(n, 0.0) for n in W.NAMES])
            else:  # IDIM-LS entries store physical parameters only: refit with the benchmark filter
                asym = "asymmetric" in name
                coef = idim_coef(L.idim_ls(q, F, 100.0, asym)["beta"], asym)
            if W.physical(coef) is None:
                continue
            _, sim = sim_errors(coef, val)
            valsim["main: " + name] = val["gtau"] * sim["vir"]
        np.savez_compressed(NPZ, F=val["F"], **{k: v for k, v in valsim.items()})
    rec["seconds"] = time.time() - t0
    return rec


def done_tasks():
    out = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            out.add((r["sigma"], r["seed"]))
    return out


def main():
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get("NPROC", "4")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    have = done_tasks()
    tasks = [(s, k) for s in SIGMAS for k in (SEEDS if s > 0 else [0]) if (s, k) not in have]
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        tasks = tasks[:1]
    print("tasks", len(tasks), "procs", nproc, flush=True)
    with Pool(nproc) as pool, open(OUT, "a") as fh:
        for rec in pool.imap_unordered(one, tasks):
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            print(rec["sigma"], rec["seed"], round(rec["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
