"""EMPS study, part 4: fault detection on the measured records.

The two measured records of the benchmark are used as healthy operation: the estimation record E
(DATA_EMPS) and the cross-test record P (DATA_EMPS_PULSES, with the pulses counted as part of the known
drive force, so that P is healthy too). Faults are added to a measured record through their closed-loop
signature. The benchmark's closed loop (PD controller, saturation, reference trajectory, pulses) is
simulated twice with the benchmark's IDIM-LS plant, once healthy and once with the fault switched on at
t_on, and the differences are added to the measurements:
    q_faulty = q_meas + (q_sim,fault - q_sim,healthy),   F_faulty = F_meas + (F_sim,fault - F_sim,healthy).
The measured noise, quantization and model mismatch therefore stay in the data, and the controller reacts
to the fault as it would on the drive. Faults: loss of actuator gain (the drive delivers (1 - a) times the
commanded force), increase of viscous friction, increase of Coulomb friction, added payload mass.

Residuals (all in N, all from the same relation identified once on the clean estimation record):
  weak      the weak-form residual of the CWS relation (positions and force command only), sliding test
            functions of half-width 60 ms (the narrowest width of the identification), unit integral;
  same      the same relation evaluated with the benchmark's band-pass derivatives (Butterworth 100 Hz,
            central differences) and smoothed by the same test function (matched filtering);
  sames     as `same`, but with the direction of motion (Coulomb and asymmetric viscous terms) taken from
            the turning points of the position record, as in the weak residual (control);
  idim      the conventional parity residual of the benchmark's IDIM-LS model (asymmetric friction,
            100 Hz band-pass derivatives), sample by sample;
  idimt     the same with the band-pass cut-off chosen from 2 to 100 Hz on the calibration data (the
            cut-off with the smallest threshold), for each noise draw;
  kf        the normalized innovation of an extended Kalman filter on the IDIM-LS model, with state
            (q, qdot), position measurement and the force command as input. Its process and measurement
            noise are chosen on the calibration data by the innovation likelihood, for each noise draw.
Monitoring statistic: root mean square of the residual over the last 1 s.
Calibration and test use disjoint data. The first half of each record (t < 12.42 s) is healthy calibration
data, with its own noise draw; the threshold of each residual is 1.1 times its largest statistic over the
first halves of both records. Faults start in the second half (10 onsets from 13.5 to 16.5 s). Scores:
detection within 7 s of the onset, false alarms between 13 s and the onset, and false alarms over the
whole healthy second half.
Output: results_mssp/emps_faults.json
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402
import emps_disturbance as D  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp", "emps_faults.json")
MAIN = os.path.join(ROOT, "results_mssp", "emps_main.json")
DT = 1e-3
HALF = 60                       # test-function half-width (samples)
WIN = 1.0                       # monitoring window (s)
HORIZON = 7.0                   # detection horizon after the onset (s)
ONSETS = np.linspace(13.5, 16.5, 10)
T_SPLIT, T_TEST, T_END = 12.42, 13.0, 24.7
MARGIN = 1.1
SIGMAS = [0.0, 1e-5, 3e-5, 1e-4]   # added position noise (m)
NSEED = int(os.environ.get("EF_SEEDS", "20"))   # noise draws per record when sigma > 0
FAULTS = {"actuator": [0.02, 0.05, 0.10], "viscous": [0.10, 0.25], "coulomb": [0.25, 0.50],
          "mass": [0.05, 0.10]}
METHODS = ("weak", "same", "sames", "idim", "idimt", "kf")
BASE = ("weak", "same", "sames", "idim")
CUTOFFS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
KF_QV = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)     # velocity process-noise intensity ((m/s)^2/s)
KF_R0 = (1e-14, 1e-13, 1e-12, 1e-11)            # measurement-noise variance on top of sigma^2 (m^2)


def kf_innovations(Y, Fb, beta, qv, R):
    """Extended Kalman filter on M qdd = F - friction(qd), run on a batch of records at once.
    Y, Fb: (B, N) positions and force commands; qv, R: (B,) noise parameters. Returns the
    normalized innovations (B, N) and their log-likelihood terms log S + e^2/S (B, N)."""
    M, fvp, fcp, fvm, fcm = beta
    B, N = Y.shape
    xq, xv = Y[:, 0].copy(), np.zeros(B)
    P11, P12, P22 = R.copy(), np.zeros(B), np.full(B, 1e-2)
    Z = np.empty((B, N))
    LL = np.empty((B, N))
    for k in range(N):
        e = Y[:, k] - xq
        S = P11 + R
        K1, K2 = P11 / S, P12 / S
        xq = xq + K1 * e
        xv = xv + K2 * e
        P22 = P22 - K2 * P12
        P12 = (1 - K1) * P12
        P11 = (1 - K1) * P11
        Z[:, k] = e / np.sqrt(S)
        LL[:, k] = np.log(S) + e * e / S
        pos = xv > 0
        fric = np.where(pos, fvp * xv + fcp, fvm * xv - fcm)
        dfr = np.where(pos, fvp, fvm)
        a = 1.0 - DT * dfr / M
        xq = xq + DT * xv
        xv = xv + DT * (Fb[:, k] - fric) / M
        n11 = P11 + 2 * DT * P12 + DT * DT * P22
        n12 = a * (P12 + DT * P22)
        n22 = a * a * P22 + qv * DT
        P11, P12, P22 = n11, n12, n22
    return Z, LL


def plant(kind=None, size=0.0, k_on=None):
    M, Fv, Fc, off = (L.REF[k] for k in ("M", "Fv", "Fc", "off"))

    def acc(q, v, F, k):
        m, fv, fc, f = M, Fv, Fc, F
        if kind is not None and k >= k_on:
            if kind == "actuator":
                f = (1 - size) * F
            elif kind == "viscous":
                fv = Fv * (1 + size)
            elif kind == "coulomb":
                fc = Fc * (1 + size)
            elif kind == "mass":
                m = M * (1 + size)
        return (f - off - fv * v - fc * np.sign(v)) / m
    return acc


_HEALTHY = {}


def signature(args):
    """Closed-loop fault signature (dq, dF) on record `which`."""
    which, kind, size, t_on = args
    d = L.load(which)
    if which not in _HEALTHY:
        _HEALTHY[which] = L.simulate_closed_loop(d, plant())
    h = _HEALTHY[which]
    k_on = int(round(t_on / DT))
    f = L.simulate_closed_loop(d, plant(kind, size, k_on))
    return (which, kind, size, float(t_on)), (f["q"] - h["q"], d["gtau"] * (f["vir"] - h["vir"]))


def moving_rms(x, n):
    c = np.cumsum(np.r_[0.0, x ** 2])
    out = np.full(x.size, np.nan)
    out[n - 1:] = np.sqrt((c[n:] - c[:-n]) / n)
    return out


class Monitor:
    def __init__(self):
        m = json.load(open(MAIN))
        self.coef = np.array([m["models"]["CWS"]["terms"].get(n, 0.0) for n in W.NAMES])
        e = L.load("est")
        self.beta = L.idim_ls(e["qm"], e["F"], 100.0, asym=True)["beta"]
        self.Wd, self.centers = {}, {}
        for w in ("est", "val"):
            N = e["t"].size
            self.Wd[w], self.centers[w] = D.sliding(N, HALF)
        self.n = int(round(WIN / DT))

    def deriv_switch(self, q, F, Wd, s):
        """Derivative residual of the CWS relation with the switching signal s from positions."""
        c = dict(zip(W.NAMES, self.coef))
        qf, dq, ddq = L.bandpass(q, 100.0)
        z = (qf - W.Q_MID) / W.Q_HALF
        th = {"D1[q]": dq, "D1[g+]": dq * (s > 0), "s": s, "1": np.ones_like(dq), "z": z, "z^2": z ** 2,
              "z^3": z ** 3, "D1[z^2/2]": z * dq / W.Q_HALF, "s*z": s * z}
        rhs = ddq - sum(c[n] * v for n, v in th.items() if c[n] != 0)
        return Wd[0] @ (rhs / c["F"] - F)

    def kf_stats(self, which, Y, Fb, qv, R):
        """Moving RMS (last WIN s) of the normalized EKF innovation, on the time grid of stats()."""
        Z, _ = kf_innovations(Y, Fb, self.beta, qv, R)
        c = self.centers[which]
        return np.vstack([moving_rms(z, self.n) for z in Z[:, c]])

    def kf_choose(self, Ys, Fs, sigma):
        """Noise parameters of the EKF with the largest innovation likelihood on the calibration
        halves of the given records (same grid for all records)."""
        grid = [(qv, r0) for qv in KF_QV for r0 in KF_R0]
        Y = np.vstack([y for y in Ys for _ in grid])
        Fb = np.vstack([f for f in Fs for _ in grid])
        qv = np.array([g[0] for _ in Ys for g in grid])
        R = np.array([sigma ** 2 + g[1] for _ in Ys for g in grid])
        _, LL = kf_innovations(Y, Fb, self.beta, qv, R)
        n_cal = int(T_SPLIT / DT)
        score = LL[:, L.N_BORDER:n_cal].sum(1).reshape(len(Ys), len(grid)).sum(0)
        qv_b, r0_b = grid[int(np.argmin(score))]
        return qv_b, sigma ** 2 + r0_b

    def stats(self, which, q, F):
        Wd, c = self.Wd[which], self.centers[which]
        s, gp, _ = W.switching_signals(q)
        res = {"weak": D.weak_force(self.coef, q, F, s, gp, Wd),
               "same": D.deriv_force(self.coef, q, F, Wd, 100.0),
               "sames": self.deriv_switch(q, F, Wd, s)}
        for fc in CUTOFFS:
            X, y = L.idim_regressors(q, F, fc, asym=True)
            r = np.full(q.size, np.nan)
            r[L.N_BORDER - 1:] = X @ self.beta - y
            res[f"idim{fc:g}"] = r[c]
        res["idim"] = res["idim100"]
        return {k: moving_rms(v, self.n) for k, v in res.items()}, c * DT


def run_level(args):
    sigma, sd = args
    rec = {w: L.load(w) for w in ("est", "val")}
    sig = SIG
    mon = Monitor()
    lev = {"healthy": {m: [] for m in METHODS}, "thresholds": {m: [] for m in METHODS}, "runs": []}
    for sd in [sd]:
        rng = np.random.default_rng([4242, int(1e7 * sigma), sd])
        cal = {}
        qcal = {}
        for w in ("est", "val"):
            qcal[w] = rec[w]["qm"] + sigma * rng.standard_normal(rec[w]["qm"].size)
            st, ts = mon.stats(w, qcal[w], rec[w]["F"])
            cal[w] = {m: float(np.nanmax(st[m][ts < T_SPLIT])) for m in st}
        kq, kr = mon.kf_choose([qcal["est"], qcal["val"]], [rec["est"]["F"], rec["val"]["F"]], sigma)
        lev.setdefault("kf_params", []).append([kq, kr])
        for w in ("est", "val"):
            sk = mon.kf_stats(w, qcal[w][None], rec[w]["F"][None], np.array([kq]), np.array([kr]))[0]
            cal[w]["kf"] = float(np.nanmax(sk[ts < T_SPLIT]))
        thr = {m: MARGIN * max(cal["est"][m], cal["val"][m]) for m in cal["est"]}
        fc_best = min(CUTOFFS, key=lambda fc: thr[f"idim{fc:g}"])
        thr["idimt"] = thr[f"idim{fc_best:g}"]
        lev.setdefault("cutoff", []).append(fc_best)
        for m in METHODS:
            lev["thresholds"][m].append(thr[m])
        for test in ("est", "val"):
            noise_t = sigma * rng.standard_normal(rec[test]["qm"].size)
            st_h, ts = mon.stats(test, rec[test]["qm"] + noise_t, rec[test]["F"])
            st_h["idimt"] = st_h[f"idim{fc_best:g}"]
            # EKF on the healthy record and all faulted versions of it, as one batch
            keys = [(kind, a, float(t_on)) for kind, sizes in FAULTS.items() for a in sizes for t_on in ONSETS]
            Yb = np.vstack([rec[test]["qm"] + noise_t] + [rec[test]["qm"] + noise_t + sig[(test,) + kk][0] for kk in keys])
            Fb = np.vstack([rec[test]["F"]] + [rec[test]["F"] + sig[(test,) + kk][1] for kk in keys])
            KS = mon.kf_stats(test, Yb, Fb, np.full(len(Yb), kq), np.full(len(Yb), kr))
            st_h["kf"] = KS[0]
            kf_of = {kk: KS[i + 1] for i, kk in enumerate(keys)}
            win = (ts >= T_TEST) & (ts <= T_END)
            for m in METHODS:
                lev["healthy"][m].append(dict(alarm=bool(np.nanmax(st_h[m][win]) > thr[m]),
                                              ratio=float(np.nanmax(st_h[m][win]) / thr[m]), record=test))
            for kind, sizes in FAULTS.items():
                for a in sizes:
                    for t_on in ONSETS:
                        dq, dF = sig[(test, kind, a, float(t_on))]
                        st_f, _ = mon.stats(test, rec[test]["qm"] + noise_t + dq, rec[test]["F"] + dF)
                        st_f["idimt"] = st_f[f"idim{fc_best:g}"]
                        st_f["kf"] = kf_of[(kind, a, float(t_on))]
                        row = dict(record=test, seed=sd, kind=kind, size=a, t_on=float(t_on))
                        for m in METHODS:
                            v = st_f[m]
                            pre = (ts >= T_TEST) & (ts < t_on)
                            post = (ts >= t_on) & (ts < t_on + HORIZON)
                            k = np.flatnonzero(post & (v > thr[m]))
                            row[m] = dict(false_alarm=bool(np.any(v[pre] > thr[m])), detected=bool(k.size),
                                          delay=float(ts[k[0]] - t_on) if k.size else None,
                                          peak_ratio=float(np.nanmax(v[post]) / thr[m]),
                                          pre_ratio=float(np.nanmax(v[pre]) / thr[m]))
                        lev["runs"].append(row)
    return sigma, lev


def merge(a, b):
    if a is None:
        return b
    for key in ("healthy", "thresholds"):
        for m in METHODS:
            a[key][m] += b[key][m]
    a["runs"] += b["runs"]
    a["cutoff"] = a.get("cutoff", []) + b.get("cutoff", [])
    a["kf_params"] = a.get("kf_params", []) + b.get("kf_params", [])
    return a


SIG = {}


def _init(sig):
    SIG.update(sig)


def traces(signature_val):
    """Statistics of one run (5 % actuator gain loss on P), for the figure, at three noise levels.
    The tuned derivative residual uses the cut-off that gives the smallest threshold."""
    rec = {w: L.load(w) for w in ("est", "val")}
    mon = Monitor()
    dq, dF = signature_val
    tr = {}
    for sigma in (0.0, 3e-5, 1e-4):
        rng = np.random.default_rng([99, int(1e7 * sigma)])
        qn = rec["val"]["qm"] + sigma * rng.standard_normal(rec["val"]["qm"].size)
        st, ts = mon.stats("val", qn + dq, rec["val"]["F"] + dF)
        thr, qcal = {}, {}
        for w in ("est", "val"):
            qcal[w] = rec[w]["qm"] + sigma * rng.standard_normal(rec[w]["qm"].size)
            st_c, tc = mon.stats(w, qcal[w], rec[w]["F"])
            for m, v in st_c.items():
                thr[m] = max(thr.get(m, 0.0), MARGIN * float(np.nanmax(v[tc < T_SPLIT])))
        kq, kr = mon.kf_choose([qcal["est"], qcal["val"]], [rec["est"]["F"], rec["val"]["F"]], sigma)
        for w in ("est", "val"):
            sk = mon.kf_stats(w, qcal[w][None], rec[w]["F"][None], np.array([kq]), np.array([kr]))[0]
            thr["kf"] = max(thr.get("kf", 0.0), MARGIN * float(np.nanmax(sk[ts < T_SPLIT])))
        st["kf"] = mon.kf_stats("val", (qn + dq)[None], (rec["val"]["F"] + dF)[None], np.array([kq]), np.array([kr]))[0]
        fc = min(CUTOFFS, key=lambda c: thr[f"idim{c:g}"])
        st["idimt"], thr["idimt"] = st[f"idim{fc:g}"], thr[f"idim{fc:g}"]
        tr[str(sigma)] = dict(t=ts[::20].tolist(), t_on=float(ONSETS[4]), cutoff=fc,
                              **{m: np.nan_to_num(st[m][::20], nan=0.0).tolist() for m in METHODS},
                              **{f"thr_{m}": thr[m] for m in METHODS})
    return tr


def main():
    rec = {w: L.load(w) for w in ("est", "val")}
    jobs = [(w, k, a, t) for w in ("est", "val") for k, sizes in FAULTS.items() for a in sizes for t in ONSETS]
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    with ProcessPoolExecutor(max_workers=ncpu) as ex:
        sig = dict(ex.map(signature, jobs, chunksize=4))
    print("signatures done", len(sig), flush=True)
    out = dict(config=dict(half_ms=HALF, win_s=WIN, horizon_s=HORIZON, onsets=ONSETS.tolist(), sigmas=SIGMAS,
                           seeds=NSEED, faults=FAULTS, plant=L.REF, t_split=T_SPLIT, t_test=T_TEST,
                           margin=MARGIN), levels={})
    tasks = [(sg, sd) for sg in SIGMAS for sd in (range(NSEED) if sg > 0 else [0])]
    parts = {}
    with ProcessPoolExecutor(max_workers=ncpu, initializer=_init, initargs=(sig,)) as ex:
        for sigma, lev in ex.map(run_level, tasks):
            parts[sigma] = merge(parts.get(sigma), lev)
    for sigma in SIGMAS:
        lev = parts[sigma]
        if True:
            out["levels"][str(sigma)] = lev
            for kind, sizes in FAULTS.items():
                for a in sizes:
                    rr = [r for r in lev["runs"] if r["kind"] == kind and r["size"] == a]
                    print(sigma, kind, a, " ".join(
                        f"{m}: det {np.mean([r[m]['detected'] for r in rr]):.2f} fa {np.mean([r[m]['false_alarm'] for r in rr]):.2f}"
                        for m in METHODS), flush=True)
            print(sigma, "healthy alarms", {m: np.mean([h["alarm"] for h in lev["healthy"][m]]) for m in METHODS},
                  "thr", {m: np.round(np.mean(lev["thresholds"][m]), 2) for m in METHODS}, flush=True)
    mon = Monitor()
    out["trace"] = traces(sig[("val", "actuator", 0.05, float(ONSETS[4]))])
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    if "--traces" in sys.argv:          # recompute only the figure traces into an existing result file
        res = json.load(open(OUT))
        res["trace"] = traces(signature(("val", "actuator", 0.05, float(ONSETS[4])))[1])
        json.dump(res, open(OUT, "w"), indent=1)
        print("traces updated")
    else:
        main()
