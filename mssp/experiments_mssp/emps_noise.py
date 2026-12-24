"""EMPS study, part 2: identification from a noisier position sensor.

The drive ran on its encoder (resolution far below 1 um). We add white Gaussian noise of standard deviation
sigma_q to the recorded positions of the estimation record, as if a coarser external sensor (camera, laser
tracker) were used for identification while the drive kept its encoder for control. The cross-test record
is left untouched, so every model is scored against the real behaviour of the drive.

Per (sigma_q, seed): turning points from the noisy positions; every method tunes its own smoothing
parameter on the split of the estimation record (fit on 75%, closed-loop force error on the last 25%),
is refitted on the whole record, and is scored on the cross-test record (closed-loop simulation and the
inverse-model force reconstruction). IDIM-LS is run with the benchmark's filter (100 Hz) and with its
Butterworth cut-off tuned on the same split, for both friction models.
Output: results_mssp/emps_noise.jsonl (one line per run; finished runs are skipped on restart).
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

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_noise.jsonl")
SIGMAS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
SEEDS = range(20)
SG_WINDOWS = (21, 51, 101, 201, 401)
CUTOFFS = (5.0, 10.0, 20.0, 50.0, 100.0)


def idim_coef(beta, asym):
    """Express IDIM-LS estimates as relation coefficients of emps_weak.NAMES."""
    c = dict.fromkeys(W.NAMES, 0.0)
    if asym:
        M, Fvp, Fcp, Fvm, Fcm = beta
        # friction = Fvm*v + (Fvp-Fvm)*v*[v>0] + ((Fcp+Fcm)/2) s + (Fcp-Fcm)/2
        c.update({"F": 1 / M, "D1[q]": -Fvm / M, "D1[g+]": -(Fvp - Fvm) / M,
                  "s": -(Fcp + Fcm) / 2 / M, "1": -(Fcp - Fcm) / 2 / M})
    else:
        M, Fv, Fc, off = beta
        c.update({"F": 1 / M, "D1[q]": -Fv / M, "s": -Fc / M, "1": -off / M})
    return np.array([c[n] for n in W.NAMES])


def one(task):
    sigma, seed = task
    t0 = time.time()
    est, val = L.load("est"), L.load("val")
    rng = np.random.default_rng(1000 * seed + int(round(1e7 * sigma)))
    q = est["qm"] + sigma * rng.standard_normal(est["qm"].size)
    F = est["F"]
    estn = dict(est, qm=q)  # band-passed 'measured' signals in the split score are not used
    N = q.size
    n_fit = int(0.75 * N)
    fi = np.arange(n_fit)
    s, gp, tps = W.switching_signals(q)
    sf, gpf, _ = W.switching_signals(q[fi])
    rec = dict(sigma=sigma, seed=seed, n_turning=int(tps.size), methods={})

    def score(name, coef, tuned):
        r = dict(tuned=tuned, terms={n: float(x) for n, x in zip(W.NAMES, coef) if x != 0})
        ph = W.physical(coef)
        r["physical"] = None if ph is None else {k: v for k, v in ph.items() if k != "extra_terms"}
        r["sim_val_F"] = sim_errors(coef, val)[0]["F"] if ph is not None else float("inf")
        r["ctv_val"] = ctv_general(coef, val)
        rec["methods"][name] = r

    weak = {
        "CWS": lambda A, b, Ws, qq, FF, ss, gg: W.cws(A, b, Ws, qq, FF, ss, gg)["coef"],
        "MSTLS (WSINDy)": lambda A, b, Ws, qq, FF, ss, gg: W.mstls_fit(A, b),
        "Weak LS, asymmetric structure": lambda A, b, Ws, qq, FF, ss, gg:
            W.restricted_ls(A, b, W.CORE_ASYM),
    }
    designs = {wd: W.weak_design(q[fi], F[fi], sf, gpf, wd) for wd in W.WIDTHS}
    for name, f in weak.items():
        best = None
        for wd in W.WIDTHS:
            A, b, Ws = designs[wd]
            c = f(A, b, Ws, q[fi], F[fi], sf, gpf)
            e = split_force_error(c, est, n_fit) if c[W.NAMES.index("F")] != 0 else float("inf")
            if best is None or e < best[0]:
                best = (e, wd)
        A, b, Ws = W.weak_design(q, F, s, gp, best[1])
        score(name, f(A, b, Ws, q, F, s, gp), list(best[1]))
    best = None
    for win in SG_WINDOWS:
        c = W.sindy_fit(q[fi], F[fi], win)
        e = split_force_error(c, est, n_fit) if c[W.NAMES.index("F")] != 0 else float("inf")
        if best is None or e < best[0]:
            best = (e, win)
    score("SINDy (strong form)", W.sindy_fit(q, F, best[1]), best[1])
    for asym in (False, True):
        tag = "IDIM-LS" + (", asymmetric" if asym else "")
        b100 = L.idim_ls(q, F, 100.0, asym)["beta"]
        score(tag + " (100 Hz)", idim_coef(b100, asym), 100.0)
        best = None
        for fc in CUTOFFS:
            bb = L.idim_ls(q[fi], F[fi], fc, asym)["beta"]
            e = split_force_error(idim_coef(bb, asym), est, n_fit)
            if best is None or e < best[0]:
                best = (e, fc)
        score(tag + " (tuned)", idim_coef(L.idim_ls(q, F, best[1], asym)["beta"], asym), best[1])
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
