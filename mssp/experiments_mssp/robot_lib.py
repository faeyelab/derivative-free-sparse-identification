"""KUKA KR300 R2500 industrial robot (Weigand, Goetz, Ulmen and Ruskowski, TU Kaiserslautern, 2022,
doi:10.26204/data/5): loading and the weak-form design for axis 1.

Axis 1 is the vertical base axis. Its coordinate is cyclic: neither the kinetic energy nor gravity
depends on q1, so its Euler-Lagrange equation is d/dt p1 = tau1 - friction, with momentum
p1 = sum_j M_1j(q2, ..., q6) qdot_j. The axis-1 inertia M_11 changes with the arm pose through q2 and
q3. Theorem 1 then predicts that axis 1 has no derivative-free relation while the pose changes:
the term M_11(q2, q3) qdot_1 is not the time derivative of a function of the positions. When the pose
is held, M_11 is constant and J d2q1/dt2 is derivative-free.

Data: raw recordings at 250 Hz, secondary (load-side) encoders for axes 1-3, motor resolvers for
axes 4-6, motor torques. The last recording is the benchmark's test set. The data are not
redistributed. Download Robot_Identification_Benchmark_With_Raw_Data.rar from the DOI above and
extract it so that data_ext/robot/raw/raw_data/recording_*.mat exist."""
from __future__ import annotations

import glob
import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import decimate, savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data_ext", "robot", "raw", "raw_data")
DT_RAW = 0.004
DEC = 10                      # 250 Hz -> 25 Hz (the motion has no power above 0.5 Hz)
DT = DT_RAW * DEC


def files():
    """Recordings sorted by recording time (the benchmark's order; the last one is its test set)."""
    def key(p):
        b = os.path.basename(p).replace(".mat", "").split("_")
        hh, mm = b[-2].rstrip("H"), b[-1].rstrip("M")
        return int(hh) * 60 + int(mm)
    return sorted(glob.glob(os.path.join(RAW, "recording_*.mat")), key=key)


def load(path):
    """Positions (rad) of the six axes, axis-1 motor torque (Nm), measured axis-1 velocity (rad/s),
    decimated to 25 Hz with a zero-phase FIR anti-alias filter."""
    d = loadmat(path, squeeze_me=True)
    q = np.vstack([d["q_se_meas"][:3], d["q_mot_meas"][3:]]).astype(float) * np.pi / 180
    tau = d["tau_meas"].astype(float)
    qd1 = d["qd_se_meas"][0].astype(float) * np.pi / 180
    dec = lambda x: decimate(x, DEC, ftype="fir", zero_phase=True)
    q = np.vstack([dec(x) for x in q])
    return dict(t=np.arange(q.shape[1]) * DT, q=q, tau=np.vstack([dec(x) for x in tau]), qd1_meas=dec(qd1),
                name=os.path.basename(path))


def turning_points(q, win=13):
    """Indices where the velocity changes sign, from positions only (as for the EMPS drive)."""
    qs = savgol_filter(q, win, 3)
    v = savgol_filter(q, win, 3, deriv=1, delta=DT)
    amp = np.abs(v).max()
    s = np.where(v > 0.02 * amp, 1, np.where(v < -0.02 * amp, -1, 0))
    nz = np.where(s != 0)[0]
    tps, last, first = [], s[nz[0]], int(s[nz[0]])
    for i in nz[1:]:
        if s[i] != last:
            j0 = max(i - win, 0)
            seg = qs[j0:i + 1]
            tps.append(j0 + (int(np.argmax(seg)) if last > 0 else int(np.argmin(seg))))
            last = s[i]
    return np.array(tps, int), first


def switching(q):
    tps, s0 = turning_points(q)
    s = np.empty(q.size)
    edges = np.r_[0, tps, q.size]
    sign = s0
    for a, b in zip(edges[:-1], edges[1:]):
        s[a:b] = sign
        sign = -sign
    return s


def pose_functions(q):
    """Trigonometric functions of the arm pose (q2, q3) that appear in the axis-1 inertia of an
    elbow arm with a shoulder offset: first and second harmonics of q2, q2+q3 and their mix."""
    a, b = q[1], q[1] + q[2]
    return {
        "cos q2": np.cos(a), "sin q2": np.sin(a), "cos 2q2": np.cos(2 * a), "sin 2q2": np.sin(2 * a),
        "cos q23": np.cos(b), "sin q23": np.sin(b), "cos 2q23": np.cos(2 * b), "sin 2q23": np.sin(2 * b),
        "cos(q2+q23)": np.cos(a + b), "sin(q2+q23)": np.sin(a + b),
        "cos q3": np.cos(q[2]), "sin q3": np.sin(q[2]),
    }


def bumps(n, half, p=4, spacing=0.4):
    """Test functions psi, psi', psi'' (rows) of half-width `half` samples on a grid of n samples."""
    t = np.arange(n) * DT
    tau = half * DT
    step = max(int(round(spacing * half)), 1)
    centers = np.arange(half, n - half, step) * DT
    Z = (t[None, :] - centers[:, None]) / tau
    inside = np.abs(Z) < 1
    om = np.where(inside, 1 - Z ** 2, 0.0)
    Psi = om ** p
    dPsi = np.where(inside, -2 * p * Z * om ** (p - 1), 0.0) / tau
    ddPsi = np.where(inside, -2 * p * om ** (p - 1) + 4 * p * (p - 1) * Z ** 2 * om ** (p - 2), 0.0) / tau ** 2
    return Psi * DT, dPsi * DT, ddPsi * DT


def design(rec, halves=(25, 50), velocity="positions"):
    """Weak design of axis 1. Returns (columns dict name -> array over test functions, target, kinds)
    where kind is 'free' for derivative-free columns and 'vel' for columns that need the velocity.

    Weak form of d/dt p1 = r u1 - f1 against psi: -int psi' p1 = int psi (r u1 - f1).
      J d2q1/dt2           -> int psi'' q1                         (derivative-free)
      viscous qdot1        -> -int psi' q1                         (derivative-free)
      Coulomb s(t)         -> int psi s                            (derivative-free)
      offset               -> int psi                              (derivative-free)
      d/dt[h(q) qdot1]     -> -int psi' h(q) qdot1                 (needs qdot1)
    Derivative-free surrogates offered to the library as well:
      D2[q1 h(q)]          -> int psi'' q1 h(q)
      D1[h(q)]             -> -int psi' h(q)
      h(q)                 -> int psi h(q)
    Control columns with the velocity but without the momentum structure (pose-dependent viscous
    friction):
      V[h(q) qdot1]        -> int psi h(q) qdot1                   (needs qdot1)
    """
    q, u = rec["q"], rec["tau"][0]
    q1 = q[0]
    if velocity == "measured":
        v1 = rec["qd1_meas"]
    else:
        v1 = savgol_filter(q1, 13, 3, deriv=1, delta=DT)
    s = switching(q1)
    H = pose_functions(q)
    cols, kinds, target = {}, {}, []
    blocks = {}
    for half in halves:
        Psi, dPsi, ddPsi = bumps(q1.size, half)
        nrm = 1 / np.sqrt(half * DT)
        c = {"D2[q1]": ddPsi @ q1, "D1[q1]": -dPsi @ q1, "s": Psi @ s, "1": Psi @ np.ones_like(q1)}
        k = {"D2[q1]": "free", "D1[q1]": "free", "s": "free", "1": "free"}
        for nm, h in H.items():
            c[f"D1[{nm} q1']"] = -dPsi @ (h * v1)
            k[f"D1[{nm} q1']"] = "vel"
            c[f"D2[q1 {nm}]"] = ddPsi @ (q1 * h)
            k[f"D2[q1 {nm}]"] = "free"
            c[f"D1[{nm}]"] = -dPsi @ h
            k[f"D1[{nm}]"] = "free"
            c[f"{nm}"] = Psi @ h
            k[f"{nm}"] = "free"
            c[f"V[{nm} q1']"] = Psi @ (h * v1)
            k[f"V[{nm} q1']"] = "vel"
        for nm in c:
            blocks.setdefault(nm, []).append(c[nm] * nrm)
        kinds.update(k)
        target.append((Psi @ u) * nrm)
    cols = {nm: np.concatenate(v) for nm, v in blocks.items()}
    return cols, np.concatenate(target), kinds


def window_meta(rec, halves=(25, 50)):
    """Per test function, in the order of design(): how much the arm pose changes inside the window
    (weighted standard deviation of (q2, q3), rad) and the mean axis-1 speed (rad/s)."""
    q = rec["q"]
    n = q.shape[1]
    v1 = np.abs(savgol_filter(q[0], 13, 3, deriv=1, delta=DT))
    pv, sp = [], []
    for half in halves:
        Psi, _, _ = bumps(n, half)
        w = Psi / Psi.sum(1, keepdims=True)
        sd = [np.sqrt(np.maximum(w @ q[j] ** 2 - (w @ q[j]) ** 2, 0.0)) for j in (1, 2)]
        pv.append(np.hypot(*sd))
        sp.append(w @ v1)
    return np.concatenate(pv), np.concatenate(sp)
