"""Theorem 1 on a measured industrial robot: axis 1 of the KUKA KR300 R2500.

Axis 1 is cyclic, and its inertia M_11 changes with the arm pose (q2, q3). Theorem 1 predicts:
  * where the pose is held inside a test window, a derivative-free model reaches the same residual
    as a model with the momentum term d/dt[M_11(q) qdot_1], because M_11 is constant there;
  * where the pose changes, no derivative-free model can, and the momentum model wins.
We test both predictions out of sample. Each of the 12 recordings is held out in turn; models are
fitted by least squares on the weak designs of the other 11 and scored on the held-out one, per test
window. Windows in which axis 1 moves (mean speed at least 0.02 rad/s) are grouped into quintiles of how
much the pose changes inside the window; windows at rest are reported separately.

Models (all share the derivative-free physical part: inertia J d2q1/dt2, viscous and Coulomb friction,
offset):
  A   physical part only (4 columns)
  B   A + momentum columns d/dt[h(q) qdot1] for 12 pose functions h (16 columns, needs velocity)
  Bm  as B with the measured (encoder) velocity
  Bv  A + pose-dependent viscous friction h(q) qdot1 (16 columns, needs velocity, no momentum)
  Cm  A + derivative-free surrogates d2/dt2[q1 h(q)] (16 columns)
  C   A + all derivative-free surrogates d2/dt2[q1 h], d/dt h, h (40 columns)

Output: results_mssp/robot.json and results_mssp/robot_windows.npz (per-window residuals)."""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot_lib as R  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_mssp")
NQ = 5                      # pose-variation quintiles
TOP, BOT = [3, 4], [0, 1]   # top and bottom 40 % of moving windows
V_MIN = 0.02                # rad/s, mean axis-1 speed of a moving window


def main():
    paths = R.files()
    recs = [R.load(p) for p in paths]
    nrec = len(recs)
    Dp = [R.design(r) for r in recs]
    Dm = [R.design(r, velocity="measured") for r in recs]
    meta = [R.window_meta(r) for r in recs]
    H = list(R.pose_functions(recs[0]["q"]).keys())
    phys = ["D2[q1]", "D1[q1]", "s", "1"]
    models = {
        "A": (Dp, phys),
        "B": (Dp, phys + [f"D1[{h} q1']" for h in H]),
        "Bm": (Dm, phys + [f"D1[{h} q1']" for h in H]),
        "Bv": (Dp, phys + [f"V[{h} q1']" for h in H]),
        "Cm": (Dp, phys + [f"D2[q1 {h}]" for h in H]),
        "C": (Dp, phys + [f"D2[q1 {h}]" for h in H] + [f"D1[{h}]" for h in H] + H),
    }

    def stack(D, sel, idx):
        A = np.vstack([np.stack([D[i][0][c] for c in sel], 1) for i in idx])
        b = np.concatenate([D[i][1] for i in idx])
        return A, b

    mov = [m[1] >= V_MIN for m in meta]
    pv_mov = np.concatenate([m[0][k] for m, k in zip(meta, mov)])
    edges = np.quantile(pv_mov, np.linspace(0, 1, NQ + 1))
    edges[0] = 0.0
    edges[-1] = max(edges[-1], max(m[0].max() for m in meta)) + 1e-12
    REST = NQ                   # group id of the windows at rest
    qid = [np.where(k, np.clip(np.digitize(m[0], edges) - 1, 0, NQ - 1), REST) for m, k in zip(meta, mov)]

    # leave-one-recording-out residuals per window
    err = {k: [] for k in models}
    for k, (D, sel) in models.items():
        for te in range(nrec):
            A, b = stack(D, sel, [i for i in range(nrec) if i != te])
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            At, bt = stack(D, sel, [te])
            err[k].append(At @ x - bt)
    tgt = [Dp[i][1] for i in range(nrec)]

    def rel(k, rec_idx, qs):
        e2 = sum(np.sum(err[k][i][np.isin(qid[i], qs)] ** 2) for i in rec_idx)
        b2 = sum(np.sum(tgt[i][np.isin(qid[i], qs)] ** 2) for i in rec_idx)
        return float(np.sqrt(e2 / b2))

    allrec = list(range(nrec))
    res = {"quintile_edges_deg": (edges * 180 / np.pi).round(3).tolist(),
           "pooled": {k: [rel(k, allrec, [q]) for q in range(NQ)] for k in models},
           "pooled_all": {k: rel(k, allrec, list(range(NQ + 1))) for k in models},
           "pooled_moving": {k: rel(k, allrec, list(range(NQ))) for k in models},
           "pooled_rest": {k: rel(k, allrec, [REST]) for k in models},
           "share_moving": float(np.mean(np.concatenate(mov))),
           "per_recording_top": {k: [rel(k, [i], TOP) for i in allrec] for k in models},
           "per_recording_bottom": {k: [rel(k, [i], BOT) for i in allrec] for k in models},
           "per_recording_moving": {k: [rel(k, [i], list(range(NQ))) for i in allrec] for k in models}}
    tests = {}
    # all p values are two-sided
    for a, b in (("B", "Cm"), ("B", "C"), ("B", "Bv"), ("B", "A"), ("Bm", "Cm"), ("Bm", "C")):
        for lab in ("moving", "top", "bottom"):
            ra = np.array(res[f"per_recording_{lab}"][a])
            rb = np.array(res[f"per_recording_{lab}"][b])
            wins = int(np.sum(ra < rb))
            tests[f"{a}_vs_{b}_{lab}"] = dict(
                wins=wins, n=nrec,
                sign_p=float(binomtest(wins, nrec, 0.5).pvalue),
                wilcoxon_p=float(wilcoxon(rb - ra).pvalue),
                median_gap=float(np.median(rb - ra)),
                median_rel_gap=float(np.median((rb - ra) / rb)))
    res["tests"] = tests

    # the benchmark's own split: train on the first 11 recordings, test on the last
    split = {}
    for k, (D, sel) in models.items():
        A, b = stack(D, sel, allrec[:-1])
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        At, bt = stack(D, sel, [nrec - 1])
        e = At @ x - bt
        m = np.isin(qid[-1], TOP)  # moving windows with a large pose change
        split[k] = dict(all=float(np.linalg.norm(e) / np.linalg.norm(bt)),
                        top=float(np.linalg.norm(e[m]) / np.linalg.norm(bt[m])),
                        ncol=len(sel))
    res["benchmark_split"] = split

    # fitted axis-1 inertia J(q) = J0 + sum c_h h(q) over the recorded poses (model B, all data)
    D, sel = models["B"]
    A, b = stack(D, sel, allrec)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    J = np.concatenate([x[0] + sum(x[4 + i] * hv for i, hv in enumerate(R.pose_functions(r["q"]).values()))
                        for r in recs])
    res["inertia"] = dict(J_min=float(J.min()), J_max=float(J.max()), J_p05=float(np.quantile(J, 0.05)),
                          J_p95=float(np.quantile(J, 0.95)), ratio_p95_p05=float(np.quantile(J, 0.95) / np.quantile(J, 0.05)),
                          viscous=float(x[1]), coulomb=float(x[2]),
                          J_const_modelA=float(np.linalg.lstsq(*stack(Dp, phys, allrec), rcond=None)[0][0]))

    # exact best subsets of size <= 3 from the union of momentum columns and their derivative-free
    # surrogates (24 candidates), on top of the physical part, fitted on the first 11 recordings
    cand = [f"D1[{h} q1']" for h in H] + [f"D2[q1 {h}]" for h in H]
    A0, b0 = stack(Dp, phys + cand, allrec[:-1])
    At0, bt0 = stack(Dp, phys + cand, [nrec - 1])
    best = {}
    for kk in (1, 2, 3):
        rows = []
        for sub in itertools.combinations(range(len(cand)), kk):
            cols = list(range(4)) + [4 + j for j in sub]
            x = np.linalg.lstsq(A0[:, cols], b0, rcond=None)[0]
            r_tr = np.linalg.norm(A0[:, cols] @ x - b0) / np.linalg.norm(b0)
            rows.append((r_tr, sub, x, cols))
        rows.sort(key=lambda t: t[0])
        r_tr, sub, x, cols = rows[0]
        r_te = np.linalg.norm(At0[:, cols] @ x - bt0) / np.linalg.norm(bt0)
        best[kk] = dict(terms=[cand[j] for j in sub], train=float(r_tr), test=float(r_te),
                        n_velocity=int(sum(j < len(H) for j in sub)))
    res["best_subsets"] = best

    # data description
    qall = np.hstack([r["q"][:3] for r in recs]) * 180 / np.pi
    res["data"] = dict(recordings=nrec, samples_per_recording=int(recs[0]["q"].shape[1]), dt=R.DT,
                       range_deg=[float(np.ptp(qall[j])) for j in range(3)],
                       windows=int(sum(len(t) for t in tgt)), halves_s=[25 * R.DT, 50 * R.DT],
                       files=[os.path.basename(p) for p in paths])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "robot.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(OUT, "robot_windows.npz"),
                        pv=np.concatenate([m[0] for m in meta]), speed=np.concatenate([m[1] for m in meta]),
                        rec=np.concatenate([np.full(len(t), i) for i, t in enumerate(tgt)]),
                        group=np.concatenate(qid),
                        target=np.concatenate(tgt), **{f"err_{k}": np.concatenate(v) for k, v in err.items()})
    for k in models:
        print(f"{k:3s}", " ".join(f"{v:.4f}" for v in res["pooled"][k]),
              f"| moving {res['pooled_moving'][k]:.4f} rest {res['pooled_rest'][k]:.4f} all {res['pooled_all'][k]:.4f}")
    for k, v in tests.items():
        print(k, v)
    print(json.dumps(res["benchmark_split"], indent=0))
    print(json.dumps(res["inertia"], indent=0))
    print(json.dumps(best, indent=0))


if __name__ == "__main__":
    main()
