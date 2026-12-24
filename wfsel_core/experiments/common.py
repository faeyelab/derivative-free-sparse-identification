"""Shared experiment infrastructure: task execution + JSONL output."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wfsel.systems import (ALL_SYSTEMS, SYSTEMS_BY_NAME, GROUP_ORDER,  # noqa: E402
                            simulate, add_noise)
from wfsel.model import wfs_ode, bayes_sindy, DEFAULTS                        # noqa: E402
from wfsel.baselines import make_baselines                                    # noqa: E402
from wfsel.metrics import eval_equation, interval_coverage                    # noqa: E402

NOISE_LEVELS = [0.0, 1e-3, 1e-2, 5e-2]
SEEDS = [0, 1, 2, 3, 4]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results")

BASELINES = make_baselines()


def wfs_variant(opts):
    def run(t, X, sys, sigma_rel, seed):
        return wfs_ode(t, X, sys, sigma_rel, seed, opts=opts)
    return run

METHODS = {
    "WFS": wfs_variant({}),
    "WFS-L1": wfs_variant({"L": 1}),
    "BayesSINDy": bayes_sindy,
    **BASELINES,
}

ABLATIONS = {
    "WFS": {},
    "WFS-GLS": {"gls": True},
    "WFS-L1": {"L": 1},
    "WFS-noBoot": {"bootstrap": False},
    "WFS-MAP": {"ebic_refine": False, "bootstrap": False},
    "WFS-VI": {"use_vi": True, "bootstrap": False},
    "WFS-noDeriv": {"drop_deriv": True},
    "WFS-noEIV": {"eiv": False},
    "WFS-noTotDev": {"drop_totdev": True},
}


def run_cell(args):
    """One (system, method, sigma, seed) cell -> list of per-equation rows."""
    sys_name, method, sigma, seed, opts = args
    sysd = SYSTEMS_BY_NAME[sys_name]
    rows = []
    try:
        if opts and opts.get("drop_deriv"):
            import copy
            sysd = copy.deepcopy(sysd)
            sysd.lib = dict(sysd.lib, deriv=False)
            opts = {k: v for k, v in opts.items() if k != "drop_deriv"}
        if opts and opts.get("drop_totdev"):
            import copy
            sysd = copy.deepcopy(sysd)
            sysd.lib = dict(sysd.lib, totdev2=False)
            opts = {k: v for k, v in opts.items() if k != "drop_totdev"}
        d = simulate(sysd, seed=seed)
        X = add_noise(d["X"], sigma, seed=seed)
        t0 = time.perf_counter()
        if method.startswith("WFS") or method.startswith("SENS:"):
            res = wfs_ode(d["t"], X, sysd, sigma, seed, opts=opts or {})
        elif method == "BayesSINDy":
            res = bayes_sindy(d["t"], X, sysd, sigma, seed)
        else:
            res = BASELINES[method](d["t"], X, sysd, sigma, seed)
        wall = time.perf_counter() - t0
        for e, r in enumerate(res):
            m = eval_equation(r["names"], r["support"], r["coef"],
                              sysd.truth[e])
            row = dict(system=sys_name, group=sysd.group, method=method,
                       sigma=sigma, seed=seed, eq=e, wall=wall,
                       runtime=float(r.get("runtime", wall)), **m)
            if "map_support" in r:
                dep = set(n for n, s in zip(r["names"], r["support"]) if s)
                mp = set(n for n, s in zip(r["names"], r["map_support"]) if s)
                row["map_agree"] = float(dep == mp)
                mm = eval_equation(r["names"], r["map_support"],
                                   r["coef"], sysd.truth[e])
                row["map_f1"] = mm["f1"]
                for ci in ("ci_post", "ci_ols", "ci_split", "ci_eiv"):
                    lo, hi = r.get(ci, r["ci_ols"])
                    cv = interval_coverage(r["names"], lo, hi, sysd.truth[e])
                    row[f"{ci}_cov"] = cv["coverage"]
                    row[f"{ci}_width"] = cv["width"]
                    row[f"{ci}_covsel"] = cv["cov_sel"]
            pred = {n: float(c) for n, c, s in
                    zip(r["names"], r["coef"], r["support"]) if s}
            row["pred"] = pred
            rows.append(row)
    except Exception:
        rows.append(dict(system=sys_name, method=method, sigma=sigma,
                         seed=seed, error=traceback.format_exc()[-800:]))
    return rows


def run_grid(tasks, out_name, n_proc=None):
    n_proc = n_proc or int(os.environ.get("WFS_NPROC",
                                          min(32, os.cpu_count())))
    out_path = os.path.join(RESULTS_DIR, out_name)
    t0 = time.time()
    with Pool(n_proc) as pool, open(out_path, "w") as f:
        done = 0
        for rows in pool.imap_unordered(run_cell, tasks, chunksize=1):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"[{out_name}] {done}/{len(tasks)} cells "
                      f"({time.time() - t0:.0f}s)", flush=True)
    print(f"[{out_name}] DONE {len(tasks)} cells in {time.time()-t0:.0f}s",
          flush=True)
    return out_path
