"""EMPS study, part 3: estimating an unmeasured external force from positions.

The cross-test record DATA_EMPS_PULSES contains 25 force pulses added to the drive command after the
controller (pulses_N, added after the saturation in the benchmark's Simulink model; the recorded vir is the
controller output plus the pulse, checked to correlation 0.999). Here the pulses are hidden from the model:
the known input is the controller output F_c = gtau (vir - pulses), and the pulse force d = gtau pulses
plays the role of an unmeasured external force (a contact or collision force on the axis).

The identified relation qdd = sum_j xi_j theta_j + xi_F (F_c + d) gives, for a test function psi with unit
integral,  d_psi = ( int psi qdd - sum_j xi_j int psi theta_j ) / xi_F - int psi F_c ,
computed in weak form (positions only, sliding bumps of half-width 25 ms centred at every sample), and the
same quantity from band-pass derivatives (Butterworth filtfilt and central differences, the benchmark's
IDIM process) smoothed by the same psi. Both use the relation that CWS identified on the clean estimation
record. Positions are degraded with white noise as in part 2. Scores: RMS error against the psi-smoothed
true force, and detection of the pulses with a threshold equal to the largest |d_psi| on the estimation
record (no pulses, independent noise draw).
Output: results_mssp/emps_disturbance.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_disturbance.json")
MAIN = os.path.join(ROOT, "results_mssp", "emps_main.json")
HALF = 25  # samples
SIGMAS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4]
SEEDS = range(10)
DT = 1e-3


def sliding(N, m):
    zz = np.arange(-m, m + 1) / m
    om = 1.0 - zz ** 2
    p = 4
    tau = m * DT
    k0 = om ** p
    k1 = -2 * p * zz * om ** (p - 1) / tau
    k2 = (-2 * p * om ** (p - 1) + 4 * p * (p - 1) * zz ** 2 * om ** (p - 2)) / tau ** 2
    norm = k0.sum() * DT
    centers = np.arange(m, N - m)
    rows = np.repeat(np.arange(centers.size), 2 * m + 1)
    cols = (centers[:, None] + np.arange(-m, m + 1)[None, :]).ravel()
    mk = lambda kv: sp.csr_matrix((np.tile(kv, centers.size) * DT / norm, (rows, cols)),
                                  shape=(centers.size, N))
    return {0: mk(k0), 1: mk(-k1), 2: mk(k2)}, centers


def weak_force(coef, q, Fc, s, gp, Wd):
    c = dict(zip(W.NAMES, coef))
    acc = Wd[2] @ q
    for name, k, G, _ in W.LIB:
        if name != "F" and c[name] != 0:
            acc = acc - c[name] * (Wd[k] @ G(q, Fc, s, gp))
    return acc / c["F"] - Wd[0] @ Fc


def deriv_force(coef, q, Fc, Wd, freq_fil=100.0):
    c = dict(zip(W.NAMES, coef))
    qf, dq, ddq = L.bandpass(q, freq_fil)
    z = (qf - W.Q_MID) / W.Q_HALF
    sg = np.sign(dq)
    th = {"D1[q]": dq, "D1[g+]": dq * (dq > 0), "s": sg, "1": np.ones_like(dq), "z": z,
          "z^2": z ** 2, "z^3": z ** 3, "D1[z^2/2]": z * dq / W.Q_HALF, "s*z": sg * z}
    rhs = ddq - sum(c[n] * v for n, v in th.items() if c[n] != 0)
    return Wd[0] @ (rhs / c["F"] - Fc)


def segments(on):
    idx = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(idx[0::2], idx[1::2]))


def scores(dhat, dtrue_s, thr, on_c, centers):
    out = dict(rmse=float(np.sqrt(np.mean((dhat - dtrue_s) ** 2))),
               corr=float(np.corrcoef(dhat, dtrue_s)[0, 1]))
    det, delays, fa = 0, [], 0
    segs_on = segments(on_c)
    for a, b in segs_on:
        hit = np.flatnonzero(np.abs(dhat[a:b]) > thr)
        if hit.size:
            det += 1
            delays.append(float(hit[0] * DT))
    segs_off = segments(~on_c)
    for a, b in segs_off:
        if np.any(np.abs(dhat[a:b]) > thr):
            fa += 1
    out.update(detected=det, n_pulses=len(segs_on), false_alarm_segments=fa, n_off=len(segs_off),
               median_delay_s=float(np.median(delays)) if delays else None, threshold=float(thr))
    return out


def main():
    m = json.load(open(MAIN))
    coef = np.array([m["models"]["CWS"]["terms"].get(n, 0.0) for n in W.NAMES])
    est, val = L.load("est"), L.load("val")
    N = val["t"].size
    Wd, centers = sliding(N, HALF)
    Fc_val = val["gtau"] * (val["vir"] - val["pulses"])
    d_true = val["gtau"] * val["pulses"]
    d_true_s = Wd[0] @ d_true
    on_c = val["pulses"][centers] != 0
    We, _ = sliding(est["t"].size, HALF)
    res = dict(model_terms=m["models"]["CWS"]["terms"], half_width_ms=HALF, pulse_force_N=float(
        d_true.max()), levels={})
    for sigma in SIGMAS:
        rows = {"weak form": [], "derivatives, 100 Hz": [], "derivatives, 20 Hz": []}
        for seed in (SEEDS if sigma > 0 else [0]):
            rng = np.random.default_rng(7000 + seed + int(1e7 * sigma))
            qv = val["qm"] + sigma * rng.standard_normal(N)
            qe = est["qm"] + sigma * rng.standard_normal(est["t"].size)
            sv, gv, _ = W.switching_signals(qv)
            se, ge, _ = W.switching_signals(qe)
            dv = weak_force(coef, qv, Fc_val, sv, gv, Wd)
            de = weak_force(coef, qe, est["F"], se, ge, We)
            rows["weak form"].append(scores(dv, d_true_s, np.abs(de).max(), on_c, centers))
            for fc in (100.0, 20.0):
                dv = deriv_force(coef, qv, Fc_val, Wd, fc)
                de = deriv_force(coef, qe, est["F"], We, fc)
                rows[f"derivatives, {int(fc)} Hz"].append(
                    scores(dv, d_true_s, np.abs(de).max(), on_c, centers))
        agg = {}
        for k, lst in rows.items():
            agg[k] = dict(rmse_N=float(np.mean([r["rmse"] for r in lst])),
                          corr=float(np.mean([r["corr"] for r in lst])),
                          detected=float(np.mean([r["detected"] for r in lst])),
                          n_pulses=lst[0]["n_pulses"],
                          false_alarm_segments=float(np.mean([r["false_alarm_segments"] for r in lst])),
                          n_off=lst[0]["n_off"],
                          median_delay_ms=float(1e3 * np.nanmedian(
                              [r["median_delay_s"] if r["median_delay_s"] is not None else np.nan
                               for r in lst])),
                          threshold_N=float(np.mean([r["threshold"] for r in lst])))
        res["levels"][str(sigma)] = agg
        print(sigma, json.dumps(agg), flush=True)
    # one trace for the figure (clean and 1e-4)
    trace = {"t": (centers * DT)[::5].tolist(), "true": d_true_s[::5].tolist()}
    for sigma in (0.0, 1e-4):
        rng = np.random.default_rng(99)
        qv = val["qm"] + sigma * rng.standard_normal(N)
        sv, gv, _ = W.switching_signals(qv)
        trace[f"weak_{sigma}"] = weak_force(coef, qv, Fc_val, sv, gv, Wd)[::5].tolist()
        trace[f"deriv100_{sigma}"] = deriv_force(coef, qv, Fc_val, Wd, 100.0)[::5].tolist()
    res["trace"] = trace
    json.dump(res, open(OUT, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
