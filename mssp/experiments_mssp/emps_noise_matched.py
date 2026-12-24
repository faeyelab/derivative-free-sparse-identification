"""EMPS study, part 2b: matched-filter controls for the derivative-based baselines.

The weak form applies one test function to the target and to every library column. The derivative-based
baselines of emps_noise.py filter the position but use the raw force, so lowering their cut-off to fight
noise also filters the two sides of the equation differently. These controls remove that mismatch:

* IDIM-LS, matched filter: the force is passed through the same zero-phase Butterworth filter as the
  position (parallel filtering), for the symmetric and the asymmetric friction model.
* IDIM-LS, asymmetric, matched filter, turning-point sign: as above, with the velocity sign taken from the
  turning points of the position record (the switching signal the weak-form methods use) instead of the
  sign of the filtered velocity.
* SINDy, matched filter: every library column that is not a Savitzky-Golay derivative (sign, force,
  position terms) is smoothed by the same Savitzky-Golay filter (degree 3, derivative order 0).

Noise draws, tuning split and scoring are those of emps_noise.py (same seeds, same random numbers).
Output: results_mssp/emps_noise_matched.jsonl (resume-safe).
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402
from emps_main import ctv_general, split_force_error, sim_errors  # noqa: E402
from emps_noise import SIGMAS, SEEDS, SG_WINDOWS, idim_coef  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_noise_matched.jsonl")
CUTOFFS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def idim_matched(q, F, fc, asym, s_tp=None):
    """IDIM-LS with the force filtered like the position; optional turning-point sign."""
    qf, dq, ddq = L.bandpass(q, fc)
    b, a = butter(4, fc / 500.0)
    Ff = L._filtfilt_matlab(b, a, F)
    sl = slice(L.N_BORDER - 1, None)
    dq, ddq, Ff = dq[sl], ddq[sl], Ff[sl]
    sg = np.sign(dq) if s_tp is None else s_tp[sl]
    if asym:
        op, om = (1 + sg) / 2, (1 - sg) / 2
        X = np.stack([ddq, dq * op, sg * op, dq * om, sg * om], 1)
    else:
        X = np.stack([ddq, dq, sg, np.ones_like(dq)], 1)
    r = L.ndecim()
    Xd = np.stack([L.decimate_matlab(X[:, j], r) for j in range(X.shape[1])], 1)
    yd = L.decimate_matlab(Ff, r)
    return np.linalg.lstsq(Xd, yd, rcond=None)[0]


def sindy_matched(q, F, win):
    qd = savgol_filter(q, win, 3, deriv=1, delta=W.DT)
    qdd = savgol_filter(q, win, 3, deriv=2, delta=W.DT)
    sm = lambda x: savgol_filter(x, win, 3, deriv=0)  # noqa: E731
    s = np.sign(qd)
    z = (q - W.Q_MID) / W.Q_HALF
    zd = qd / W.Q_HALF
    cols = {"D1[q]": qd, "D1[g+]": qd * (qd > 0), "s": sm(s), "1": np.ones_like(q), "F": sm(F),
            "z": sm(z), "z^2": sm(z ** 2), "z^3": sm(z ** 3), "D1[z^2/2]": sm(z) * zd, "s*z": sm(s * z)}
    e = win
    Ap = np.stack([cols[n] for n in W.NAMES], 1)[e:-e]
    An, bn, un = W._normalize(Ap, qdd[e:-e])
    return W.stlsq_bic(An, bn) / un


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
    s, _, tps = W.switching_signals(q)
    sf, _, _ = W.switching_signals(q[fi])
    rec = dict(sigma=sigma, seed=seed, n_turning=int(tps.size), methods={})

    def score(name, coef, tuned):
        r = dict(tuned=tuned, terms={n: float(x) for n, x in zip(W.NAMES, coef) if x != 0})
        ph = W.physical(coef)
        r["physical"] = None if ph is None else {k: v for k, v in ph.items() if k != "extra_terms"}
        r["sim_val_F"] = sim_errors(coef, val)[0]["F"] if ph is not None else float("inf")
        r["ctv_val"] = ctv_general(coef, val)
        rec["methods"][name] = r

    variants = [("IDIM-LS, matched filter", False, False),
                ("IDIM-LS, asymmetric, matched filter", True, False),
                ("IDIM-LS, asymmetric, matched filter, turning-point sign", True, True)]
    for name, asym, tp in variants:
        best = None
        for fc in CUTOFFS:
            bb = idim_matched(q[fi], F[fi], fc, asym, sf if tp else None)
            e = split_force_error(idim_coef(bb, asym), est, n_fit)
            if best is None or e < best[0]:
                best = (e, fc)
        bb = idim_matched(q, F, best[1], asym, s if tp else None)
        score(name + " (tuned)", idim_coef(bb, asym), best[1])
    best = None
    for win in SG_WINDOWS:
        c = sindy_matched(q[fi], F[fi], win)
        e = split_force_error(c, est, n_fit) if c[W.NAMES.index("F")] != 0 else float("inf")
        if best is None or e < best[0]:
            best = (e, win)
    score("SINDy, matched filter (tuned)", sindy_matched(q, F, best[1]), best[1])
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
            print(rec["sigma"], rec["seed"], round(rec["seconds"], 1),
                  {m: round(r["sim_val_F"], 2) for m, r in rec["methods"].items()}, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
