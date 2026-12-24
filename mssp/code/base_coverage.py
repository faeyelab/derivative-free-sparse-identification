"""Coverage records of the calibration study and the statistics read from them."""
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
RB = os.path.join(os.path.dirname(HERE), "results_base")


def load_coverage():
    recs, seen = [], set()
    for fn in sorted(os.listdir(RB)):
        if not fn.startswith("coverage_base_map"):
            continue
        with open(os.path.join(RB, fn)) as f:
            for line in f:
                r = json.loads(line)
                if "error" in r:
                    continue
                key = (r["system"], r["sigma"], r["rep"], r["eq"])
                if key in seen:          # a task re-run by two shards
                    continue
                seen.add(key)
                recs.append(r)
    # lack-of-fit (dispersion-scaled) intervals, same seeds and supports
    lof = {}
    for fn in sorted(os.listdir(RB)):
        if fn.startswith("coverage_lof_s"):
            with open(os.path.join(RB, fn)) as f:
                for line in f:
                    r = json.loads(line)
                    if "error" not in r:
                        lof[(r["system"], r["sigma"], r["rep"], r["eq"])] = r
    for r in recs:
        x = lof.get((r["system"], r["sigma"], r["rep"], r["eq"]))
        if x is not None and x["sel_check"] == r["sel"]:
            for k in ("cls_lof", "tsplit_lof", "oracle_lof", "phi_sel", "phi_tsplit", "phi_oracle"):
                r[k] = x[k]
    # temporal split on the raw samples (run_tsplit_raw.py) replaces the
    # row split, which is kept under "rowsplit*" for comparison
    raw = {}
    for fn in sorted(os.listdir(RB)):
        if fn.startswith("tsplit_raw_s"):
            with open(os.path.join(RB, fn)) as f:
                for line in f:
                    r = json.loads(line)
                    if "error" not in r:
                        raw[(r["system"], r["sigma"], r["rep"], r["eq"])] = r
    if raw:
        for r in recs:
            x = raw.get((r["system"], r["sigma"], r["rep"], r["eq"]))
            for k in ("tsplit", "tsplit_lof", "tsplit_est", "tsplit_est_lof", "tsplit_sel",
                      "phi_tsplit", "tsplit_rows"):
                if k in r:
                    r["rowsplit" + k[len("tsplit"):]] = r.pop(k)
            if x is not None:
                for k in ("tsplit", "tsplit_lof", "tsplit_est", "tsplit_est_lof", "tsplit_sel",
                          "phi_tsplit", "tsplit_rows"):
                    r[k] = x[k]
    # whole pipeline with the estimated noise level (run_estsigma_e2e.py)
    e2e = {}
    for fn in sorted(os.listdir(RB)):
        if fn.startswith("estsigma_e2e_s"):
            with open(os.path.join(RB, fn)) as f:
                for line in f:
                    r = json.loads(line)
                    if "error" not in r:
                        e2e[(r["system"], r["sigma"], r["rep"], r["eq"])] = r
    for r in recs:
        x = e2e.get((r["system"], r["sigma"], r["rep"], r["eq"]))
        if x is not None:
            for k in ("e2e_sel", "e2e_cls", "same_support", "f1_dep", "f1_e2e"):
                r[k] = x[k]
    return recs


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def covered(rec, key, j, level):
    if key == "post":
        u = rec["post_pit"][j]
        return u is not None and (1 - level) / 2 <= u <= (1 + level) / 2
    est, se = rec[key][j]
    if se is None or not np.isfinite(se) or se <= 0:
        return False
    return abs(est - rec["truth"][j]) <= norm.ppf(0.5 + level / 2) * se


def selected(rec, key, j):
    if key.startswith("oracle"):
        return True
    if key.startswith("tsplit"):
        return bool(rec["tsplit_sel"][j])
    if key.startswith("rowsplit"):
        return bool(rec["rowsplit_sel"][j])
    if key.startswith("e2e"):
        return bool(rec["e2e_sel"][j])
    return bool(rec["sel"][j])


def coverage_stats(recs, key, sig, level=0.9, cond=True, by="system"):
    """Pooled and per-unit coverage. by='system' or 'coef' (system, eq, term)."""
    per = defaultdict(lambda: [0, 0])
    for rec in recs:
        if rec["sigma"] != sig:
            continue
        if key != "post" and key not in rec:
            continue
        for j in range(len(rec["truth"])):
            s = selected(rec, key, j)
            if cond and not s:
                continue
            unit = rec["system"] if by == "system" else (rec["system"], rec["eq"], rec["terms"][j])
            per[unit][1] += 1
            per[unit][0] += int(s and covered(rec, key, j, level))
    k = sum(v[0] for v in per.values())
    n = sum(v[1] for v in per.values())
    ps = {s: v[0] / v[1] for s, v in per.items() if v[1] > 0}
    return dict(pooled=k / n if n else np.nan, n=n, k=k,
                sysw=np.mean(list(ps.values())) if ps else np.nan,
                smin=min(ps.values()) if ps else np.nan,
                smax=max(ps.values()) if ps else np.nan,
                per=ps, counts=dict(per))


def system_cluster_ci(recs, key, sig, level=0.9, B=2000, seed=0):
    """Per-system conditional coverage with a 95% interval that resamples whole
    noise redraws: all coefficient outcomes of one redraw (every equation and
    term, which share the trajectory noise and the selected model) stay together.
    Returns {system: (coverage, lo, hi, se)}."""
    by = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for rec in recs:
        if rec["sigma"] != sig or (key != "post" and key not in rec):
            continue
        for j in range(len(rec["truth"])):
            if not selected(rec, key, j):
                continue
            cell = by[rec["system"]][rec["rep"]]
            cell[1] += 1
            cell[0] += int(covered(rec, key, j, level))
    rng = np.random.default_rng(seed)
    out = {}
    for s_, reps in by.items():
        kk = np.array([v[0] for v in reps.values()], dtype=float)
        nn = np.array([v[1] for v in reps.values()], dtype=float)
        if nn.sum() == 0:
            continue
        idx = rng.integers(0, kk.size, size=(B, kk.size))
        bs = kk[idx].sum(axis=1) / np.maximum(nn[idx].sum(axis=1), 1)
        out[s_] = (kk.sum() / nn.sum(), float(np.quantile(bs, 0.025)),
                   float(np.quantile(bs, 0.975)), float(bs.std()))
    return out

