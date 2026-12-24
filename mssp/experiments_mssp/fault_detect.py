"""Fault detection with identified derivative-free relations (downstream use).

A derivative-free relation is a parity relation that can be evaluated from positions and inputs
alone. Its weak-form residual on sliding test functions is a residual generator that needs no
velocity or acceleration estimate. Every residual below is standardized by its standard
deviation on healthy calibration data, and the detection statistic is the moving sum of squared
standardized residuals over a fixed duration. The threshold of each method is the largest value
of its statistic on healthy calibration records (no calibration alarm), so all methods operate
at a matched false-alarm level, which is then measured on separate healthy records.

Methods
  weak, CWS      : relation identified by CWS, weak-form residual (test functions, no derivatives)
  strong, CWS    : same coefficients, residual from Savitzky-Golay derivatives at every sample
  strong, SINDy  : relation identified by strong-form SINDy (SG derivatives + STLSQ with EBIC),
                   residual from SG derivatives
The SG window is chosen per seed from {11, 21, 31, 51, 75, 101} by the smallest healthy residual.
A detection counts only when no alarm occurred before the fault onset in that record.

Part A (simulation): cart-pole with cart friction (flat, one order-two relation, the center of
mass), positions observed with fixed sensor noise (5 mm, 5 mrad), input force known. Per seed: 30 s
healthy identification record, 60 s healthy calibration record, 60 s healthy test record, and
60 s faulty records with the fault from 30 s on:
  actuator gain loss  F_applied = (1 - a) F,  a in {0.02, 0.05, 0.10, 0.20}
  cart friction       c -> c (1 + b),          b in {0.5, 1, 2}
  pole-joint damping  torque -d theta',        d in {0.01, 0.03}
The center-of-mass relation is blind to the joint fault by physics (an internal torque does not
change the horizontal momentum), which the experiment checks.
Part B (measured): Silverbox models of silverbox.json (CWS, strong-form SINDy with EBIC, linear),
monitoring on the arrow record within the training amplitude (first 32 000 samples). Injected
output-sensor faults from the onset on: gain y -> (1 + g) y, g in {0.005, 0.01, 0.02, 0.05},
and offset y -> y + o, o in {1, 2, 5, 10} mV, at eight onset times in [15, 40] s. The threshold
comes from the fault-free multisine test record; false alarms are counted on the fault-free
arrow record.
Matched-bandwidth control: "strong, CWS, same window" evaluates the CWS
relation with Savitzky-Golay derivatives at every sample and then averages that residual with the same
test functions as the weak-form residual, so both residuals have the same bandwidth and time grid. Any
remaining difference comes from where the derivatives act: on the data (products of noisy derivatives,
such as the velocity squared in D2[sin theta]) or on the test function.
Diagnostics: per seed, the healthy residual recomputed on the noise-free
positions (share of the residual that is approximation bias, not sensor noise), the ratio of the residual
scale on the healthy test record to the calibration scale, and the maximum statistic on every healthy
record and before and after every fault onset, so that methods can be compared at equal measured
false-alarm rates.
Output: results_mssp/fault_detect.json and fault_detect_traces.npz"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_core"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments_base"))
import _paths  # noqa: F401,E402
import mech_systems as MS  # noqa: E402
import silverbox as SBX  # noqa: E402
from wfsel.weakform import bump_windows  # noqa: E402
from wfsel.bayes import collapsed_gibbs  # noqa: E402
from wfsel.model import _column_normalize  # noqa: E402
from wfsel.baselines import stlsq_bic, _normalize  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results_mssp")
DT = 0.01
M_, m_, l_, g_, c_ = 1.0, 0.3, 0.5, 9.81, 0.2
SIG_ABS = np.array([5e-3, 5e-3])   # sensor noise: 5 mm on x, 5 mrad on theta (about 1% of their spread)
NSEED = int(os.environ.get("FD_SEEDS", "20"))
TAU = 0.6                 # half-width of the monitoring test function (s)
WIN = 2.4                 # duration of the moving sum (s)
T_ON = 30.0
FAULTS = {"actuator": [0.02, 0.05, 0.10, 0.20], "friction": [0.5, 1.0, 2.0], "joint": [0.01, 0.03]}
SG_WINS = (11, 21, 31, 51, 75, 101)


# ------------------------------------------------------------------ simulation
def forcing_fn(rng):
    w = rng.uniform(0.6, 3.2, 4)
    a = rng.uniform(0.8, 1.8, 4)
    p = rng.uniform(0, 2 * np.pi, 4)
    return lambda t: np.sum(a[:, None] * np.sin(np.outer(w, np.atleast_1d(t)) + p[:, None]), 0)


def simulate(T, rng, fault=None, size=0.0, x0=None, return_clean=False):
    F = forcing_fn(rng)
    x0 = [0.0, rng.uniform(-1.0, 1.0), 0.0, 0.0] if x0 is None else x0

    def rhs(t, s):
        x, th, vx, vt = s
        on = fault is not None and t >= T_ON
        Fc = float(F(t)[0])
        Fa = Fc * (1 - size) if (on and fault == "actuator") else Fc
        c = c_ * (1 + size) if (on and fault == "friction") else c_
        d = size if (on and fault == "joint") else 0.0
        Mm = np.array([[M_ + m_, m_ * l_ * np.cos(th)], [m_ * l_ * np.cos(th), m_ * l_ * l_]])
        r = np.array([Fa - c * vx + m_ * l_ * np.sin(th) * vt * vt, -m_ * g_ * l_ * np.sin(th) - d * vt])
        a = np.linalg.solve(Mm, r)
        return [vx, vt, a[0], a[1]]
    t = np.linspace(0, T, int(round(T / DT)) + 1)
    sol = solve_ivp(rhs, (0, T), x0, t_eval=t, rtol=1e-10, atol=1e-11, method="DOP853")
    assert sol.success
    Y0 = sol.y[:2].T
    Y = Y0 + SIG_ABS[None, :] * rng.standard_normal(Y0.shape)
    return (t, Y, F(t), Y0) if return_clean else (t, Y, F(t))


# ------------------------------------------------------------------ identification
def library():
    s = MS.cartpole(True)
    tgt, atoms, _ = s["targets"]["cart (D2[x])"]
    return tgt, [a for a in atoms if a[1] is not None]


def fit_cws(t, Y, Fin, tgt, atoms, seed):
    A, b = MS.design(t, Y, atoms, tgt, Fin)
    An, sc = _column_normalize(A)
    _, _, info = collapsed_gibbs(An, b, pi_0=0.1, n_iter=300, n_chains=2, seed=seed)
    S0 = MS.prune(An, b, info["map_z"].copy())
    S, _ = MS.certified_fit(t, Y, atoms, tgt, Fin, An, sc, b, S0 if S0.any() else info["map_z"],
                            k=8, kappa0=1e-3, mult=2.0)
    xi = np.zeros(len(atoms))
    xi[S] = np.linalg.lstsq(An[:, S], b, rcond=None)[0] / sc[S]
    return xi


def strong_cols(t, Y, Fin, tgt, atoms, win):
    """d^k/dt^k G(Y) at every sample by Savitzky-Golay (degree 3) on the sampled G."""
    def der(v, k):
        return v if k == 0 else savgol_filter(v, win, 3, deriv=k, delta=DT)
    cols = np.stack([der(np.asarray(G(t, Y, Fin), float), k) for _, k, G in atoms], 1)
    return cols, der(np.asarray(tgt[2](t, Y, Fin), float), 2)


def fit_sindy(t, Y, Fin, tgt, atoms, win):
    A, b = strong_cols(t, Y, Fin, tgt, atoms, win)
    e = win
    An, bn, un = _normalize(A[e:-e], b[e:-e])
    return stlsq_bic(An, bn) / un


# ------------------------------------------------------------------ residuals and statistics
def weak_residual(t, Y, Fin, tgt, atoms, xi):
    Psi, dPsi, ddPsi = bump_windows(t, TAU, p=4)
    W = {0: Psi, 1: -dPsi, 2: ddPsi}
    nrm = DT / np.sqrt(TAU)
    r = W[2] @ np.asarray(tgt[2](t, Y, Fin), float)
    for (nm, k, G), x in zip(atoms, xi):
        if x != 0:
            r = r - x * (W[k] @ np.asarray(G(t, Y, Fin), float))
    step = max(0.4 * TAU, DT)
    centers = np.arange(t[0] + TAU, t[-1] - TAU + 1e-12, step)
    return centers + TAU, r * nrm          # time at which the window is complete (causal)


def strong_residual(t, Y, Fin, tgt, atoms, xi, win):
    A, b = strong_cols(t, Y, Fin, tgt, atoms, win)
    e = win
    return t[e:-e] + win * DT / 2, (b - A @ xi)[e:-e]


def strong_residual_same_window(t, Y, Fin, tgt, atoms, xi, win):
    """Per-sample derivative residual of the same relation, averaged by the weak-form test functions."""
    A, b = strong_cols(t, Y, Fin, tgt, atoms, win)
    r = b - A @ xi
    Psi, _, _ = bump_windows(t, TAU, p=4)
    step = max(0.4 * TAU, DT)
    centers = np.arange(t[0] + TAU, t[-1] - TAU + 1e-12, step)
    return centers + TAU, (Psi @ r) * DT / np.sqrt(TAU)


def moving_sum(tt, z2, dur):
    n = max(int(round(dur / np.median(np.diff(tt)))), 1)
    c = np.convolve(z2, np.ones(n), mode="valid") / n
    return tt[n - 1:], c


def first_alarm(ts, stat, thr, t_from):
    k = np.where((ts >= t_from) & (stat > thr))[0]
    return float(ts[k[0]]) if k.size else None


# ------------------------------------------------------------------ part A
def part_a():
    tgt, atoms = library()
    names = [a[0] for a in atoms]
    seeds = []
    for sd in range(NSEED):
        rng = np.random.default_rng([31, sd])
        th0 = rng.uniform(0.8, 1.2) * rng.choice([-1.0, 1.0])     # excitation: pole starts near 1 rad
        t, Y, Fin = simulate(30.0, rng, x0=[0.0, th0, 0.0, 0.0])
        xi_c = fit_cws(t, Y, Fin, tgt, atoms, sd)
        tc, Yc, Fc, Yc0 = simulate(60.0, rng, return_clean=True)   # healthy calibration
        best = None
        for w in SG_WINS:
            xi_s = fit_sindy(t, Y, Fin, tgt, atoms, w)
            _, rs = strong_residual(tc, Yc, Fc, tgt, atoms, xi_s, w)
            v = float(np.std(rs))
            if best is None or v < best[0]:
                best = (v, w, xi_s)
        _, win, xi_s = best
        best_c = min(SG_WINS, key=lambda w: float(np.std(strong_residual(tc, Yc, Fc, tgt, atoms, xi_c, w)[1])))
        meth = {"weak, CWS": ("weak", xi_c, None), "strong, CWS": ("strong", xi_c, best_c),
                "strong, CWS, same window": ("strong_s", xi_c, best_c),
                "strong, SINDy": ("strong", xi_s, win)}

        def residual(name, tt, YY, FF):
            kind, xi, w = meth[name]
            if kind == "weak":
                return weak_residual(tt, YY, FF, tgt, atoms, xi)
            if kind == "strong_s":
                return strong_residual_same_window(tt, YY, FF, tgt, atoms, xi, w)
            return strong_residual(tt, YY, FF, tgt, atoms, xi, w)
        rec = dict(seed=sd, cws_terms=[n for n, x in zip(names, xi_c) if x != 0],
                   sindy_terms=[n for n, x in zip(names, xi_s) if x != 0], sg_sindy=win, sg_cws=best_c,
                   scale={}, calib_max={}, healthy={}, faulty={}, clean_ratio={}, test_ratio={},
                   healthy_max={}, pre_max={}, post_max={})
        for name in meth:
            tt, r = residual(name, tc, Yc, Fc)
            s = float(np.std(r))
            ts, st = moving_sum(tt, (r / s) ** 2, WIN)
            rec["scale"][name] = s
            rec["calib_max"][name] = float(st.max())
            # share of the healthy residual that remains without sensor noise (approximation bias)
            rec["clean_ratio"][name] = float(np.std(residual(name, tc, Yc0, Fc)[1]) / s)
        th_, Yh, Fh = simulate(60.0, rng)                      # healthy test
        rec["healthy_stat"] = {}
        for name in meth:
            tt, r = residual(name, th_, Yh, Fh)
            ts, st = moving_sum(tt, (r / rec["scale"][name]) ** 2, WIN)
            rec["healthy_stat"][name] = (ts, st)
            rec["healthy_max"][name] = float(st.max())
            rec["test_ratio"][name] = float(np.std(r) / rec["scale"][name])
        for fault, sizes in FAULTS.items():
            for size in sizes:
                tf, Yf, Ff = simulate(60.0, rng, fault=fault, size=size)
                for name in meth:
                    tt, r = residual(name, tf, Yf, Ff)
                    ts, st = moving_sum(tt, (r / rec["scale"][name]) ** 2, WIN)
                    rec["faulty"].setdefault(f"{fault}|{size}", {})[name] = (ts, st)
                    key = f"{fault}|{size}"
                    rec["pre_max"].setdefault(key, {})[name] = float(st[ts < T_ON].max())
                    post = st[(ts >= T_ON) & (ts <= T_ON + 20.0)]
                    rec["post_max"].setdefault(key, {})[name] = float(post.max()) if post.size else 0.0
        seeds.append(rec)
        print("A seed", sd, rec["cws_terms"], "| SINDy", rec["sindy_terms"], "| SG", win, best_c, flush=True)
    meths = list(seeds[0]["scale"])
    thr = {n: max(r["calib_max"][n] for r in seeds) for n in meths}
    res = dict(threshold=thr, seeds=NSEED, tau=TAU, win=WIN, onset=T_ON, methods=meths,
               cws_terms=[r["cws_terms"] for r in seeds], sindy_terms=[r["sindy_terms"] for r in seeds],
               far_healthy={}, far_prefault={}, detect={},
               per_seed=[{k: r[k] for k in ("seed", "calib_max", "healthy_max", "clean_ratio", "test_ratio",
                                            "pre_max", "post_max", "sg_sindy", "sg_cws")} for r in seeds])
    for n in meths:
        res["far_healthy"][n] = float(np.mean([np.any(r["healthy_stat"][n][1] > thr[n]) for r in seeds]))
    for key in seeds[0]["faulty"]:
        res["detect"][key] = {}
        for n in meths:
            delays, pre = [], []
            for r in seeds:
                ts, st = r["faulty"][key][n]
                pre.append(bool(np.any(st[ts < T_ON] > thr[n])))
                fa = first_alarm(ts, st, thr[n], T_ON)
                delays.append(None if (fa is None or pre[-1]) else fa - T_ON)
            got = [d for d in delays if d is not None and d <= 20.0]
            res["detect"][key][n] = dict(rate=len(got) / len(delays),
                                         median_delay=float(np.median(got)) if got else None,
                                         q25=float(np.quantile(got, 0.25)) if got else None,
                                         q75=float(np.quantile(got, 0.75)) if got else None,
                                         prefault_alarm=float(np.mean(pre)))
    trace = {}
    r0 = seeds[0]
    for key in ("actuator|0.05", "joint|0.03"):
        for n in meths:
            ts, st = r0["faulty"][key][n]
            trace[f"A|{key}|{n}|t"] = ts
            trace[f"A|{key}|{n}|s"] = st
    return res, trace


# ------------------------------------------------------------------ part B
def part_b():
    d = SBX.load()
    y, u = d["y"], d["u"]
    mod = json.load(open(SBX.OUT))["models"]
    M = {"weak, CWS": ("weak", mod["CWS"]["terms"]), "weak, linear": ("weak", mod["linear second order"]["terms"]),
         "strong, CWS, same window": ("strong_s", mod["CWS"]["terms"]),
         "strong, SINDy": ("strong", mod["SINDy (strong form)"]["terms"])}
    win_sg = json.load(open(SBX.OUT))["choice"]["SINDy (strong form)"]
    m = 20                                   # half-width in samples (33 ms)
    step = 8

    def coef(terms):
        return np.array([terms.get(nm, 0.0) for nm in SBX.NAMES])

    def residual(kind, terms, yy, uu):
        c = coef(terms)
        if kind == "weak":
            W = SBX.windows(yy.size, m)
            r = W[2] @ yy
            for (nm, k, G, _), x in zip(SBX.LIB, c):
                if x != 0:
                    r = r - x * (W[k] @ G(yy, uu))
            centers = np.arange(m, yy.size - m, max(int(round(0.4 * m)), 1))
            return (centers + m) * SBX.DT, r
        yd = savgol_filter(yy, win_sg, 4, deriv=1, delta=SBX.DT)
        ydd = savgol_filter(yy, win_sg, 4, deriv=2, delta=SBX.DT)
        ud = savgol_filter(uu, win_sg, 4, deriv=1, delta=SBX.DT)
        pred = np.zeros_like(yy)
        for (nm, k, G, dG), x in zip(SBX.LIB, c):
            if x == 0:
                continue
            pred += x * (ud if nm == "D1[u]" else (dG(yy, uu) * yd if k == 1 else G(yy, uu)))
        if kind == "strong_s":
            W = SBX.windows(yy.size, m)
            centers = np.arange(m, yy.size - m, max(int(round(0.4 * m)), 1))
            return (centers + m) * SBX.DT, W[0] @ (ydd - pred)
        e = win_sg
        return (np.arange(yy.size) * SBX.DT + (win_sg // 2) * SBX.DT)[e:-e], (ydd - pred)[e:-e]   # causal time

    dur = 0.5
    cal = d["test_ms"]
    mon = d["arrow_noex"]
    res = dict(methods=list(M), half_width=m, win=dur, threshold={}, scale={}, far={}, detect={})
    trace = {}
    for n, (kind, terms) in M.items():
        tt, r = residual(kind, terms, y[cal], u[cal])
        s = float(np.std(r))
        ts, st = moving_sum(tt, (r / s) ** 2, dur)
        res["scale"][n] = s
        res["threshold"][n] = float(st.max())
        tt, r = residual(kind, terms, y[mon], u[mon])
        ts, st = moving_sum(tt, (r / s) ** 2, dur)
        res["far"][n] = dict(any=bool(np.any(st > res["threshold"][n])),
                             frac=float(np.mean(st > res["threshold"][n])))
        trace[f"B|healthy|{n}|t"], trace[f"B|healthy|{n}|s"] = ts, st
    onsets = np.linspace(15.0, 40.0, 8)
    for fault, sizes in (("gain", [0.005, 0.01, 0.02, 0.05]), ("offset", [1e-3, 2e-3, 5e-3, 1e-2])):
        for size in sizes:
            key = f"{fault}|{size}"
            res["detect"][key] = {}
            for n, (kind, terms) in M.items():
                delays = []
                for t0 in onsets:
                    yy = y[mon].copy()
                    k0 = int(round(t0 / SBX.DT))
                    yy[k0:] = yy[k0:] * (1 + size) if fault == "gain" else yy[k0:] + size
                    tt, r = residual(kind, terms, yy, u[mon])
                    ts, st = moving_sum(tt, (r / res["scale"][n]) ** 2, dur)
                    fa = first_alarm(ts, st, res["threshold"][n], t0)
                    pre_alarm = bool(np.any(st[ts < t0] > res["threshold"][n]))
                    delays.append(None if (fa is None or pre_alarm) else fa - t0)
                    if fault == "offset" and size == 2e-3 and abs(t0 - onsets[3]) < 1e-9:
                        trace[f"B|{key}|{n}|t"], trace[f"B|{key}|{n}|s"] = ts, st
                        trace["B|onset"] = np.array([t0])
                got = [dl for dl in delays if dl is not None and dl <= 5.0]
                res["detect"][key][n] = dict(rate=len(got) / len(delays),
                                             median_delay=float(np.median(got)) if got else None)
            print("B", key, {n: res["detect"][key][n] for n in M}, flush=True)
    return res, trace


def main():
    ra, ta = part_a()
    print(json.dumps({k: v for k, v in ra.items() if k in ("threshold", "far_healthy")}, indent=1), flush=True)
    for key, v in ra["detect"].items():
        print("A", key, v, flush=True)
    rb, tb = part_b()
    json.dump(dict(sim=ra, silverbox=rb), open(os.path.join(OUT, "fault_detect.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "fault_detect_traces.npz"), **{**ta, **tb})
    print("DONE")


if __name__ == "__main__":
    main()
