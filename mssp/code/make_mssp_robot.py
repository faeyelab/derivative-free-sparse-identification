"""Industrial-robot assets: macros (numbers_robot.tex), the supplementary table and the figure
(fig_robot) from results_mssp/robot.json and robot_windows.npz."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments_mssp"))
import ieee_fig_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(ROOT, "results_mssp")
PAP = os.path.join(ROOT, "paper")
FIG = os.path.join(PAP, "figures")
TAB = os.path.join(PAP, "tables")
J = json.load(open(os.path.join(RES, "robot.json")))
W = np.load(os.path.join(RES, "robot_windows.npz"))
MODELS = ["A", "B", "Bm", "Bv", "Cm", "C"]
NQ = len(J["quintile_edges_deg"]) - 1
TOP, BOT = [3, 4], [0, 1]

edges = np.array(J["quintile_edges_deg"]) * np.pi / 180
qid = W["group"]            # 0..NQ-1: pose-change quintile of a moving window, NQ: window at rest


def pooled(k, qs):
    m = np.isin(qid, qs)
    return float(np.sqrt(np.sum(W[f"err_{k}"][m] ** 2) / np.sum(W["target"][m] ** 2)))


MAC = []


def macro(name, val, fmt="%.1f"):
    MAC.append("\\newcommand{\\%s}{%s}" % (name, fmt % val if not isinstance(val, str) else val))


def pfmt(p):
    """p-value as LaTeX text: 2.4e-4 -> 2\\times10^{-4}."""
    e = int(np.floor(np.log10(p)))
    return "$%.0f\\times 10^{%d}$" % (p / 10 ** e, e) if p < 1e-3 else ("%.3f" % p if p < 0.01 else "%.2f" % p)


d = J["data"]
macro("RobotNrec", d["recordings"], "%d")
macro("RobotWindows", "{:,}".format(d["windows"]).replace(",", "{,}"), "%s")
macro("RobotRangeOne", d["range_deg"][0], "%.0f")
macro("RobotRangeTwo", d["range_deg"][1], "%.0f")
macro("RobotRangeThree", d["range_deg"][2], "%.0f")
macro("RobotHz", 1 / d["dt"], "%.0f")
macro("RobotPVlo", J["quintile_edges_deg"][2], "%.1f")
macro("RobotPVhi", J["quintile_edges_deg"][3], "%.1f")
macro("RobotShareMoving", 100 * J["share_moving"], "%.0f")
macro("RobotRestA", 100 * J["pooled_rest"]["A"], "%.0f")
pvd = W["pv"] * 180 / np.pi
mv = qid < NQ
def binratio(lo, hi, a="Cm", b="B"):
    m = mv & (pvd >= lo) & (pvd < hi)
    r = lambda k: np.sqrt(np.sum(W[f"err_{k}"][m] ** 2) / np.sum(W["target"][m] ** 2))
    return float(r(a) / r(b)), int(m.sum())
lo_r, lo_n = binratio(0.0, 2.0)
hi_r, hi_n = binratio(8.0, 90.0)
macro("RobotBinLoGap", 100 * (lo_r - 1), "%.0f")
macro("RobotBinHiGap", 100 * (hi_r - 1), "%.0f")
macro("RobotSmallPoseShare", 100 * float(np.mean(pvd[mv] < 0.5)), "%.0f")
names = {"A": "A", "B": "B", "Bm": "Bm", "Bv": "Bv", "Cm": "Cm", "C": "C"}
for k in MODELS:
    macro(f"RobotTop{names[k]}", 100 * pooled(k, TOP), "%.2f")
    macro(f"RobotBot{names[k]}", 100 * pooled(k, BOT), "%.2f")
    macro(f"RobotAll{names[k]}", 100 * J["pooled_all"][k], "%.2f")
    macro(f"RobotMov{names[k]}", 100 * J["pooled_moving"][k], "%.2f")
T = J["tests"]
macro("RobotGapTop", 100 * T["B_vs_C_top"]["median_rel_gap"], "%.1f")
macro("RobotGapBot", 100 * T["B_vs_C_bottom"]["median_rel_gap"], "%.1f")
macro("RobotGapTopCm", 100 * T["B_vs_Cm_top"]["median_rel_gap"], "%.1f")
macro("RobotGapTopA", 100 * T["B_vs_A_top"]["median_rel_gap"], "%.0f")
macro("RobotGapTopBv", 100 * T["B_vs_Bv_top"]["median_rel_gap"], "%.0f")
macro("RobotWinsTop", T["B_vs_C_top"]["wins"], "%d")
macro("RobotWinsBot", T["B_vs_C_bottom"]["wins"], "%d")
macro("RobotSignPTop", pfmt(T["B_vs_C_top"]["sign_p"]), "%s")
macro("RobotWilcoxPBot", pfmt(T["B_vs_C_bottom"]["wilcoxon_p"]), "%s")
macro("RobotSignPBot", pfmt(T["B_vs_C_bottom"]["sign_p"]), "%s")
# Cm is the best derivative-free model (smallest moving residual of the two); the headline
# comparisons use it. All p values are two-sided.
macro("RobotWinsMov", T["B_vs_Cm_moving"]["wins"], "%d")
macro("RobotSignPMov", pfmt(T["B_vs_Cm_moving"]["sign_p"]), "%s")
macro("RobotWinsTopCm", T["B_vs_Cm_top"]["wins"], "%d")
macro("RobotWinsBotCm", T["B_vs_Cm_bottom"]["wins"], "%d")
macro("RobotSignPBotCm", pfmt(T["B_vs_Cm_bottom"]["sign_p"]), "%s")
macro("RobotGapMovCm", 100 * T["B_vs_Cm_moving"]["median_rel_gap"], "%.0f")
macro("RobotWinsMovBm", T["Bm_vs_Cm_moving"]["wins"], "%d")
macro("RobotGapQlo", 100 * (J["pooled"]["Cm"][0] / J["pooled"]["B"][0] - 1), "%.0f")
macro("RobotGapQhi", 100 * (J["pooled"]["Cm"][NQ - 1] / J["pooled"]["B"][NQ - 1] - 1), "%.0f")
macro("RobotAllGainCm", 100 * (1 - J["pooled_all"]["B"] / J["pooled_all"]["Cm"]), "%.1f")
_up = np.array(J["per_recording_top"]["Cm"]) / np.array(J["per_recording_top"]["B"]) > \
    np.array(J["per_recording_bottom"]["Cm"]) / np.array(J["per_recording_bottom"]["B"])
macro("RobotUpCount", int(_up.sum()), "%d")
I = J["inertia"]
macro("RobotJlo", I["J_p05"], "%.1f")
macro("RobotJhi", I["J_p95"], "%.1f")
macro("RobotJconst", I["J_const_modelA"], "%.1f")
macro("RobotJratio", I["ratio_p95_p05"], "%.1f")
bs = J["best_subsets"]
macro("RobotBestVel", sum(v["n_velocity"] for v in bs.values()), "%d")
macro("RobotBestTot", sum(len(v["terms"]) for v in bs.values()), "%d")
sp = J["benchmark_split"]
macro("RobotSplitTopB", 100 * sp["B"]["top"], "%.2f")
macro("RobotSplitTopC", 100 * sp["C"]["top"], "%.2f")
with open(os.path.join(PAP, "numbers_robot.tex"), "w") as f:
    f.write("% generated by code/make_mssp_robot.py\n" + "\n".join(MAC) + "\n")

# ------------------------------------------------------------------ supplementary table
LAB = {"A": "A: inertia, viscous, Coulomb, offset", "B": "B: A $+$ momentum $\\tfrac{d}{dt}[h(q)\\dot q_1]$",
       "Bm": "Bm: B with the encoder velocity", "Bv": "Bv: A $+$ friction $h(q)\\dot q_1$",
       "Cm": "Cm: A $+$ $\\tfrac{d^2}{dt^2}[h(q)q_1]$", "C": "C: A $+$ all derivative-free terms"}
COLS = {"A": 4, "B": 16, "Bm": 16, "Bv": 16, "Cm": 16, "C": 40}
VEL = {"A": "no", "B": "yes", "Bm": "yes", "Bv": "yes", "Cm": "no", "C": "no"}
qe = J["quintile_edges_deg"]
L = [r"\begin{tabular}{@{}lcc|ccccc|cc@{}}", r"\toprule",
     r"\textbf{Model} & \textbf{Cols.} & \textbf{Vel.} & \multicolumn{5}{c|}{\textbf{Moving, pose change in the window (deg)}} & \textbf{Moving} & \textbf{Rest} \\",
     r" & & & " + " & ".join(("%.1f--%.1f" % (qe[i], qe[i + 1])) if i < NQ - 1 else ("$>$%.1f" % qe[i]) for i in range(NQ)) + r" & & \\", r"\midrule"]
vals = {k: [100 * x for x in J["pooled"][k]] + [100 * J["pooled_moving"][k], 100 * J["pooled_rest"][k]] for k in MODELS}
fmt = ["%.2f"] * (NQ + 1) + ["%.1f"]
best = [min(round(vals[k][i], 2 if i <= NQ else 1) for k in MODELS) for i in range(NQ + 2)]
for k in MODELS:
    cells = []
    for i, v in enumerate(vals[k]):
        c = fmt[i] % v
        cells.append("\\textbf{%s}" % c if abs(round(v, 2 if i <= NQ else 1) - best[i]) < 1e-9 else c)
    L.append(" & ".join([LAB[k], str(COLS[k]), VEL[k]] + cells) + r" \\")
    if k == "Bv":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(TAB, "tab_robot.tex"), "w") as f:
    f.write("% generated by code/make_mssp_robot.py\n" + "\n".join(L) + "\n")

# ------------------------------------------------------------------ figure
import robot_lib as R  # noqa: E402

fs.apply()
rec = R.load(R.files()[-1])            # the benchmark's test recording
pv1, sp1 = R.window_meta(rec, halves=(50,))
fig = plt.figure(figsize=(fs.TEXT_W, 1.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 0.85], wspace=0.42, left=0.055, right=0.99, top=0.89,
                      bottom=0.2)
# (a) one trajectory of the test recording, windows with a large pose change shaded
ax = fig.add_subplot(gs[0, 0])
t = rec["t"]
seg = slice(0, int(round(120 / R.DT)))
deg = 180 / np.pi
for j, (c, lab) in enumerate(((fs.BLUE, "$q_1$ (base)"), (fs.ORANGE, "$q_2$ (shoulder)"), (fs.RED, "$q_3$ (elbow)"))):
    ax.plot(t[seg], deg * rec["q"][j][seg], color=c, lw=0.8, label=lab)
# windows (2 s half-width) whose pose change is in the top 40 %: shade their centres
half = 50
step = max(int(round(0.4 * half)), 1)
centres = np.arange(half, rec["q"].shape[1] - half, step)
hi = (pv1 >= edges[3]) & (sp1 >= 0.02)
for c_, h_ in zip(centres, hi):
    if h_ and t[c_] < 120:
        ax.axvspan(t[c_] - step * R.DT / 2, t[c_] + step * R.DT / 2, color="#ececec", lw=0, zorder=0)
ax.set_xlim(0, 120)
ax.set_ylim(-88, 78)
ax.set_xlabel("time (s)")
ax.set_ylabel("joint angle (deg)")
ax.legend(loc="upper center", ncol=3, handlelength=1.4, columnspacing=0.8, borderpad=0.3)
ax.set_title("(a) test recording, first 120 s", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
# (b) residual relative to model A per quintile of pose change
ax = fig.add_subplot(gs[0, 1])
x = np.arange(NQ)
STY = {"B": (fs.OURS, "*", "B: momentum (16, needs $\\dot q_1$)", 4.2, 1.0),
       "Bv": ("#8a8a8a", "s", "A + friction $h(q)\\dot q_1$ (16)", 2.6, 0.7),
       "Cm": (fs.BLUE, "o", "Cm: A + $d^2(hq_1)/dt^2$ (16)", 2.6, 0.7),
       "C": (fs.RED, "v", "C: all derivative-free (40)", 2.8, 0.7)}
A_ = np.array(J["pooled"]["A"])
for k, (c, mk, lab, ms, lw) in STY.items():
    ax.plot(x, np.array(J["pooled"][k]) / A_, color=c, marker=mk, ms=ms, lw=lw, label=lab, mew=0.4,
            zorder=4 if k == "B" else 3)
ax.axhline(1, color="black", lw=0.4)
ax.set_xticks(x)
ax.set_xticklabels(["%.1f\u2013%.1f" % (qe[i], qe[i + 1]) if i < NQ - 1 else "$>$%.1f" % qe[i] for i in range(NQ)])
ax.set_xlabel("pose change in a moving window (deg)")
ax.set_ylabel("residual / residual of A")
ax.set_ylim(0.38, 1.05)
ax.grid(True, axis="y")
ax.legend(loc="lower left", handlelength=1.6, borderpad=0.3, labelspacing=0.2)
ax.set_title("(b) held-out residual", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
# (c) per recording: best derivative-free model (Cm) over the momentum model (B), small vs large pose change
ax = fig.add_subplot(gs[0, 2])
rb = {k: np.array(J[f"per_recording_{k}"]["B"]) for k in ("bottom", "top")}
rc = {k: np.array(J[f"per_recording_{k}"]["Cm"]) for k in ("bottom", "top")}
lo, hi = rc["bottom"] / rb["bottom"], rc["top"] / rb["top"]
for i in range(lo.size):
    up = hi[i] > lo[i]
    ax.plot([0, 1], [lo[i], hi[i]], color=fs.OURS if up else "#9a9a9a", lw=0.6, zorder=2)
ax.plot(np.zeros_like(lo), lo, "o", ms=3.0, mfc="white", mec=fs.OURS, mew=0.6, zorder=3)
ax.plot(np.ones_like(hi), hi, "o", ms=3.0, mfc=fs.OURS, mec=fs.OURS, mew=0.6, zorder=3)
ax.axhline(1, color="black", lw=0.4)
ax.set_xlim(-0.35, 1.35)
ax.set_xticks([0, 1])
ax.set_xticklabels(["smallest 40 %", "largest 40 %"])
ax.set_xlabel("pose change in a moving window")
ax.set_ylabel("residual of Cm / residual of B")
ax.set_ylim(0.94, 1.28)
ax.grid(True, axis="y")
ax.set_title("(c) 12 held-out recordings", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
fs.save(fig, os.path.join(FIG, "fig_robot"))
print("wrote numbers_robot.tex (%d macros), tab_robot.tex, fig_robot" % len(MAC))
