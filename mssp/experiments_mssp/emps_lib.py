"""EMPS benchmark (Janot, Gautier and Brunot, 2019 Workshop on Nonlinear System Identification
Benchmarks): an electro-mechanical positioning system, the standard drive of a prismatic robot joint
or machine-tool axis. Only the motor position qm (incremental encoder, load side, in m) and the
controller output vir are recorded; the drive force is F = gtau * vir (N). Sampling 1 kHz, 24.84 s.

This module holds the parts shared by the EMPS scripts:
  * data loading (DATA_EMPS = estimation record, DATA_EMPS_PULSES = cross-test record with force pulses
    added to the command),
  * the benchmark's reference method IDIM-LS (Butterworth filtfilt, central differences, decimation,
    least squares), reimplemented from Script_IDIM_LS.m / Script_IDIM_LS_CTV.m,
  * the benchmark's closed-loop simulation (Simulink_EMPS_Rigide[_Pulse].slx, read from the .slx XML):
    discrete PD law nu = kv (kp (qg - q) - dqf) with qf = 0.5 q(k) + 0.5 q(k-1), dqf = (qf(k)-qf(k-1))/tec,
    one-sample delay, saturation +-10 V, pulses added after the saturation, plant
    M qdd = gtau u - offset - Fv qd - Fc sign(qd), integrated here by RK4 with 10 substeps per sample
    (the .m files use ode45 with MaxStep tec/10 and zero crossing off),
  * relative errors as in Simulation_EMPS.m (100 ||y - y_s|| / ||y||, samples 50:N).
"""
from __future__ import annotations

import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, cheby1, filtfilt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data_ext", "emps", "EMPSFiles")
FILES = {"est": "DATA_EMPS.mat", "val": "DATA_EMPS_PULSES.mat"}
# IDIM-LS values printed in the benchmark document (Script_IDIM_LS.m on DATA_EMPS)
REF = dict(M=95.1089, Fv=203.5034, Fc=20.3935, off=-3.1648)
# published closed-loop relative errors (%) of the IDIM-LS model (benchmark document, section 3.5)
REF_SIM = {"est": dict(q=0.013752, dq=0.22911, ddq=8.6036, F=5.848),
           "val": dict(q=0.0080248, dq=0.47888, ddq=19.8152, F=8.9409)}
REF_CTV = {"est": 4.0834, "val": 5.9824}  # IDIM-LS force relative errors (direct / cross-test)
VIRADM = 10.0
N_BORDER = 50  # MATLAB index 50 -> python 49


def load(which="est"):
    o = loadmat(os.path.join(DATA_DIR, FILES[which]))
    d = {k: o[k][:, 0].astype(float) for k in ("qm", "qg", "t", "vir")}
    d["pulses"] = o["pulses_N"][:, 0].astype(float) if "pulses_N" in o else np.zeros_like(d["t"])
    for k in ("kp", "kv", "gtau"):
        d[k] = float(o[k].item())
    d["dt"] = 1e-3
    d["F"] = d["gtau"] * d["vir"]
    return d


# ----------------------------------------------------------------- reference method (IDIM-LS)
def diffcent(y, pas):
    yd = np.empty_like(y)
    yd[0] = y[1] - y[0]
    yd[-1] = y[-1] - y[-2]
    yd[1:-1] = (y[2:] - y[:-2]) / 2
    return yd / pas


def _filtfilt_matlab(b, a, x):
    n = max(len(a), len(b))
    return filtfilt(b, a, x, padtype="odd", padlen=3 * (n - 1))


def bandpass(q, freq_fil=100.0, nfilt=4, fs=1000.0):
    """Benchmark band-pass process: Butterworth filtfilt then two central differences."""
    b, a = butter(nfilt, freq_fil / (fs / 2))
    qf = _filtfilt_matlab(b, a, q)
    dq = diffcent(qf, 1 / fs)
    ddq = diffcent(dq, 1 / fs)
    return qf, dq, ddq


def decimate_matlab(x, r):
    """MATLAB decimate(x, r): order-8 Chebyshev I (0.05 dB), cutoff 0.8/r, filtfilt, keep the
    samples that end at the last one (nbeg = r - (r*nout - nd))."""
    b, a = cheby1(8, 0.05, 0.8 / r)
    y = _filtfilt_matlab(b, a, x)
    nd = len(x)
    nout = int(np.ceil(nd / r))
    nbeg = r - (r * nout - nd)  # 1-based
    return y[nbeg - 1::r]


def ndecim(fs=1000.0, freq_decim=40.0):
    return int(round(0.8 * (fs / 2) / freq_decim))


def idim_regressors(q, F, freq_fil=100.0, asym=False):
    qf, dq, ddq = bandpass(q, freq_fil)
    sl = slice(N_BORDER - 1, None)
    qf, dq, ddq, F = qf[sl], dq[sl], ddq[sl], F[sl]
    if asym:
        op, om = (1 + np.sign(dq)) / 2, (1 - np.sign(dq)) / 2
        X = np.stack([ddq, dq * op, np.sign(dq) * op, dq * om, np.sign(dq) * om], 1)
    else:
        X = np.stack([ddq, dq, np.sign(dq), np.ones_like(dq)], 1)
    return X, F


def idim_ls(q, F, freq_fil=100.0, asym=False):
    """IDIM-LS estimates [M, Fv, Fc, off] (or the asymmetric five) and the relative error (%)."""
    X, y = idim_regressors(q, F, freq_fil, asym)
    r = ndecim()
    Xd = np.stack([decimate_matlab(X[:, j], r) for j in range(X.shape[1])], 1)
    yd = decimate_matlab(y, r)
    beta = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    err = yd - Xd @ beta
    se = np.std(err, ddof=1) * np.sqrt(np.diag(np.linalg.inv(Xd.T @ Xd)))
    return dict(beta=beta, se=se, relerr=float(100 * np.linalg.norm(err) / np.linalg.norm(yd)))


def ctv_relerr(beta, q, F, freq_fil=100.0, asym=False):
    """Cross-test validation of an inverse model: force rebuilt from band-passed data (%)."""
    X, y = idim_regressors(q, F, freq_fil, asym)
    r = ndecim()
    Xd = np.stack([decimate_matlab(X[:, j], r) for j in range(X.shape[1])], 1)
    yd = decimate_matlab(y, r)
    return float(100 * np.linalg.norm(yd - Xd @ beta) / np.linalg.norm(yd))


# ----------------------------------------------------------------- closed-loop simulation
def simulate_closed_loop(d, accel, sub=10, use_pulses=True, interp_pulses=True):
    """Benchmark closed loop with a general plant qdd = accel(q, qd, F, t_index).
    Returns sampled q, qd, qdd and the command vir_s (after saturation and pulses)."""
    t, qg = d["t"], d["qg"]
    kp, kv, gtau = d["kp"], d["kv"], d["gtau"]
    tec = t[9] - t[8]
    N = t.size
    pul = d["pulses"] if use_pulses else np.zeros(N)
    q, v = 0.0, 0.0
    qs, vs, acs, us = (np.empty(N) for _ in range(4))
    q_prev = 0.0
    qf_prev = 0.0
    nu_delay = 0.0  # Unit Delay initial condition 0
    h = tec / sub
    for k in range(N):
        # discrete controller at t_k (filter + derivative on sampled q)
        qf = 0.5 * q + 0.5 * q_prev
        dqf = (qf - qf_prev) / tec
        nu = kv * (kp * (qg[k] - q) - dqf)
        u = np.clip(nu_delay, -VIRADM, VIRADM) + pul[k]
        Fk = gtau * u
        qs[k], vs[k], us[k] = q, v, u
        acs[k] = accel(q, v, Fk, k)
        nu_delay = nu
        q_prev, qf_prev = q, qf
        if k == N - 1:
            break
        # plant over [t_k, t_k+1]: held controller output; the pulse table is a Repeating Sequence
        # (linear interpolation in time) added after the saturation, as in the .slx
        base = Fk - gtau * pul[k]
        p0 = pul[k]
        p1 = pul[k + 1] if interp_pulses else pul[k]
        for j in range(sub):
            fa = base + gtau * (p0 + (p1 - p0) * j / sub)
            fb = base + gtau * (p0 + (p1 - p0) * (j + 0.5) / sub)
            fc = base + gtau * (p0 + (p1 - p0) * (j + 1) / sub)
            k1q, k1v = v, accel(q, v, fa, k)
            k2q, k2v = v + 0.5 * h * k1v, accel(q + 0.5 * h * k1q, v + 0.5 * h * k1v, fb, k)
            k3q, k3v = v + 0.5 * h * k2v, accel(q + 0.5 * h * k2q, v + 0.5 * h * k2v, fb, k)
            k4q, k4v = v + h * k3v, accel(q + h * k3q, v + h * k3v, fc, k)
            q += h * (k1q + 2 * k2q + 2 * k3q + k4q) / 6
            v += h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return dict(q=qs, dq=vs, ddq=acs, vir=us)


def physical_accel(M, Fv, Fc, off):
    def acc(q, v, F, k):
        return (F - off - Fv * v - Fc * np.sign(v)) / M
    return acc


def sim_relerrs(d, sim):
    """Relative errors (%) of Simulation_EMPS.m: measured q, dq, ddq from the band-pass process."""
    qf, dq, ddq = bandpass(d["qm"])
    sl = slice(N_BORDER - 1, None)
    out = {}
    for key, meas, s in (("q", qf, sim["q"]), ("dq", dq, sim["dq"]), ("ddq", ddq, sim["ddq"]),
                         ("F", d["F"], d["gtau"] * sim["vir"])):
        m_, s_ = meas[sl], s[sl]
        out[key] = float(100 * np.linalg.norm(m_ - s_) / np.linalg.norm(m_))
    return out
