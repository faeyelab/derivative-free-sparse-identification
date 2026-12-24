"""Real laboratory apparatus: the Schmidt & Lipson (2009) measurements.

These are motion-tracked recordings of physical hardware, not
simulations.  They close the gap named in Limitation (i): each record
supplies, alongside the tracked coordinate, an **independently measured
velocity and acceleration**.  WFS never touches those channels ---
it identifies the second-order equation from the coordinate alone ---
so the measured acceleration is a genuine held-out target and gives a
quantitative score on real data without requiring ground-truth
coefficients.

Records used (`real_*` = physical apparatus):
  real_pend_a_1     pendulum,          angle o, accel a, rate w
  real_linear_a_1   air-track spring,  position x, accel a, velocity v
  real_double_pend_h_1  chaotic double pendulum (2 angles)
  real_double_linear_h_1  coupled linear oscillators

For each we report: the recovered equation, the R^2 of its predicted
acceleration against the measured acceleration, and the same for a
strong-form SINDy reference that must estimate the derivatives
numerically.  For the pendulum we additionally report the implied
g/L and pendulum length.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wfsel.library import build_library, strong_design
from wfsel.model import fit_equation
from wfsel.weakform import estimate_derivative, smooth_states, weak_design
from wfsel.baselines import stlsq_bic, _normalize
from wfsel.refine import _ols

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "invar_datasets")
RESULTS = os.path.join(BASE, "results")

LIB = dict(poly_deg=3, trig_x=True, exp_negx=False, forcing=False,
           deriv=True, deriv_poly=True, totdev2=False, target_order=2)


def load(fname, trial=None):
    d = np.loadtxt(os.path.join(DATA, fname), comments="%")
    if trial is None:
        trial = d[0, 0]
    d = d[d[:, 0] == trial]
    return d[:, 1], d[:, 2:]          # time, channels


def _predict_acc(names, coef, q, qdot):
    """Evaluate the recovered RHS pointwise (for scoring only)."""
    out = np.zeros_like(q)
    for n, c in zip(names, coef):
        if abs(c) < 1e-300:
            continue
        if n == "1":
            out += c
        elif n == "x":
            out += c * q
        elif n == "x^2":
            out += c * q ** 2
        elif n == "x^3":
            out += c * q ** 3
        elif n == "x^4":
            out += c * q ** 4
        elif n == "sin(x)":
            out += c * np.sin(q)
        elif n == "cos(x)":
            out += c * np.cos(q)
        elif n == "x'":
            out += c * qdot
        elif n == "x x'":
            out += c * q * qdot
        elif n == "x^2 x'":
            out += c * q ** 2 * qdot
    return out


def _r2(pred, meas):
    ss = np.sum((meas - pred) ** 2)
    tt = np.sum((meas - meas.mean()) ** 2)
    return float(1.0 - ss / tt) if tt > 0 else float("nan")


def run_one(label, fname, acc_col, vel_col, seed=0):
    t, C = load(fname)
    q = C[:, 0]
    acc = C[:, acc_col]
    vel = C[:, vel_col]
    dt = float(np.median(np.diff(t)))
    T = t[-1] - t[0]

    feats = build_library(LIB, 1)
    names = [f.name for f in feats]
    X = q[:, None]
    tau_list = [0.02 * T, 0.05 * T, 0.10 * T]

    # --- WFS: coordinate only, no derivative of the data ---------
    A, b, S, _ = weak_design(feats, t, X, 0, 2, tau_list)
    r = fit_equation(A, b, None, seed=seed,
                     opts=dict(bootstrap=True, n_boot=30, n_iter=300,
                               n_chains=2, eiv=False))
    sel = {n: float(c) for n, c, g in zip(names, r["coef"], r["support"]) if g}
    pred = _predict_acc(names, r["coef"], q, vel)
    out = dict(dataset=label, file=fname, n=int(t.size), dt=dt,
               span=float(T), selected=sel,
               incl_prob={n: float(p) for n, p in
                          zip(names, r["incl_prob"]) if p > 0.05},
               r2_measured_acc=_r2(pred, acc))

    # --- strong-form SINDy reference, same state library --------------
    spec = dict(LIB, deriv=False, deriv_poly=False)
    f2 = build_library(spec, 1)
    n2 = [f.name for f in f2]
    Xs = smooth_states(X, dt, 1e-2)
    tgt = estimate_derivative(q, dt, 1e-2, order=2)
    Ap = strong_design(f2, t, Xs)
    m = max(5, int(0.02 * t.size))
    An, bn, un = _normalize(Ap[m:-m], tgt[m:-m])
    xi = stlsq_bic(An, bn) / un
    out["sindy_reference"] = {n: float(c) for n, c in zip(n2, xi)
                              if abs(c) > 1e-10}
    out["r2_sindy"] = _r2(_predict_acc(n2, xi, q, vel), acc)

    # --- pendulum: implied g/L and length ------------------------------
    if "sin(x)" in sel:
        gl = -sel["sin(x)"]
        out["implied_g_over_L"] = float(gl)
        if gl > 0:
            out["implied_length_m"] = float(9.81 / gl)
    # observed period, for reference
    zc = np.where(np.diff(np.signbit(q - q.mean())))[0]
    if zc.size > 3:
        out["observed_period_s"] = float(2 * np.mean(np.diff(t[zc])))
    return out


if __name__ == "__main__":
    rows = []
    for label, fname, ai, vi in [
            ("real pendulum", "real_pend_a_1.txt", 1, 2),
            ("real air-track oscillator", "real_linear_a_1.txt", 1, 2)]:
        rows.append(run_one(label, fname, ai, vi))
        print(json.dumps(rows[-1], indent=1)[:900], flush=True)
    with open(os.path.join(RESULTS, "apparatus.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("DONE apparatus", flush=True)


# ======================================================================
# Coupled 2-DOF apparatus: identify both equations from POSITIONS ONLY.
#
# real_double_linear_h_1 records (x1, x2, v1, v2) but NO acceleration,
# so the held-out-acceleration protocol above does not apply.  Instead
# we validate physically: a linear 2-DOF system has normal-mode
# frequencies fixed by the stiffness matrix, and those are measurable
# from the record by FFT without any model.  We identify K from the
# positions alone and compare eig(K) against the measured spectrum.
# ======================================================================

def run_coupled(label="real coupled oscillators",
                fname="real_double_linear_h_1.txt", seed=0):
    t, C = load(fname)
    X = C[:, :2]                      # x1, x2   (v1, v2 never used)
    dt = float(np.median(np.diff(t)))
    T = t[-1] - t[0]
    spec = dict(poly_deg=1, trig_x=False, exp_negx=False, forcing=False,
                deriv=True, deriv_poly=False, totdev2=False, target_order=2)
    feats = build_library(spec, 2)
    names = [f.name for f in feats]
    tau_list = [0.02 * T, 0.05 * T, 0.10 * T]

    K, eqs = np.zeros((2, 2)), []
    for i in range(2):
        A, b, S, _ = weak_design(feats, t, X, i, 2, tau_list)
        r = fit_equation(A, b, None, seed=seed,
                         opts=dict(bootstrap=True, n_boot=30, n_iter=300,
                                   n_chains=2, eiv=False))
        sel = {n: float(c) for n, c, g in zip(names, r["coef"], r["support"]) if g}
        eqs.append(sel)
        for j, nm in enumerate(("x", "y")):
            K[i, j] = -sel.get(nm, 0.0)

    # model normal modes vs. measured spectrum (FFT of the coordinates).
    # The record spans only ~6 cycles of the slow mode, so the rectangular
    # window leaks power into sidebands within ~0.12 Hz of the main peak;
    # we therefore take *local maxima* separated by >= 0.5 Hz rather than
    # the top-k bins, which would otherwise return leakage as a "mode".
    w2 = np.linalg.eigvals(K).real
    model_f = np.sort(np.sqrt(np.abs(w2))) / (2 * np.pi)
    fr = np.fft.rfftfreq(X.shape[0], dt)
    P = sum(np.abs(np.fft.rfft(X[:, i] - X[:, i].mean())) ** 2 for i in range(2))
    P[fr < 0.05] = 0.0
    loc = [k for k in range(1, len(P) - 1)
           if P[k] > P[k - 1] and P[k] >= P[k + 1] and P[k] > 1e-3 * P.max()]
    loc.sort(key=lambda k: -P[k])
    meas_f = []
    for k in loc:
        if all(abs(fr[k] - g) >= 0.5 for g in meas_f):
            meas_f.append(float(fr[k]))
        if len(meas_f) == 2:
            break
    meas_f = np.sort(meas_f)

    return dict(dataset=label, file=fname, n=int(t.size), dt=dt, span=float(T),
                equations=eqs, stiffness=K.tolist(),
                model_modes_hz=model_f.tolist(),
                measured_modes_hz=[float(f) for f in meas_f],
                mode_err_pct=[float(100 * abs(a - b) / b)
                              for a, b in zip(model_f, meas_f)])


if __name__ == "__main__" and os.environ.get("WFS_COUPLED"):
    out = run_coupled()
    print(json.dumps(out, indent=1), flush=True)
    with open(os.path.join(RESULTS, "apparatus_coupled.jsonl"), "w") as f:
        f.write(json.dumps(out) + "\n")
    print("DONE coupled", flush=True)
