"""Fig. 4: fault detection with identified derivative-free relations, with the same-window derivative control.

(a) Simulated cart-pole with cart friction (seed 0): detection statistic over its threshold for
    a 5% actuator gain loss from 30 s, for the three residual generators, and for a pole-joint
    damping fault with the weak-form CWS residual.
(b) Detection rate over all seeds for every fault and size, with the healthy false-alarm rate of
    each residual generator in the legend.
(c) Measured Silverbox record with a 2 mV output-sensor offset injected at the marked time.
Data: results_mssp/fault_detect.json and fault_detect_traces.npz (experiments_core/fault_detect.py).
Run: python code/make_fig_fault_core.py  (writes paper/figures/fig_fault_core.pdf/.png)"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import ieee_fig_style as fs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "paper", "figures")
RT = os.path.join(ROOT, "results_mssp")

fs.apply()
plt.rcParams["font.family"] = ["STIXGeneral", "DejaVu Serif"]
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")

R = json.load(open(os.path.join(RT, "fault_detect.json")))
T = np.load(os.path.join(RT, "fault_detect_traces.npz"))
A, B = R["sim"], R["silverbox"]
COL = {"weak, CWS": fs.OURS, "strong, CWS": fs.BLUE, "strong, CWS, same window": "#6a3d9a", "strong, SINDy": "#8a8a8a", "weak, linear": fs.ORANGE}
LAB = {"weak, CWS": "weak form, CWS", "strong, CWS": "derivatives, CWS model", "strong, CWS, same window": "derivatives, same window",
       "strong, SINDy": "derivatives, SINDy model", "weak, linear": "weak form, linear model"}


def log_axis(ax, exps):
    ax.set_yscale("log")
    ax.set_yticks([10.0 ** e for e in exps])
    ax.set_yticklabels(["1" if e == 0 else "10" + str(e).translate(SUP) for e in exps])
    ax.yaxis.set_minor_locator(plt.NullLocator())


fig, axs = plt.subplots(1, 3, figsize=(fs.TEXT_W, 1.72),
                        gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.0], wspace=0.42))
# (a) simulated traces
ax = axs[0]
for n in [m for m in A["methods"] if m != "strong, CWS, same window"]:
    t = T[f"A|actuator|0.05|{n}|t"]
    ax.plot(t, T[f"A|actuator|0.05|{n}|s"] / A["threshold"][n], color=COL[n], lw=0.8 if n == "weak, CWS" else 0.6,
            label=LAB[n], zorder=3 if n == "weak, CWS" else 2)
n = "weak, CWS"
ax.plot(T[f"A|joint|0.03|{n}|t"], T[f"A|joint|0.03|{n}|s"] / A["threshold"][n], color=fs.OURS, lw=0.7,
        ls=(0, (2, 1.2)), label="weak form, CWS, joint fault")
ax.axhline(1.0, color="black", lw=0.6)
ax.axvline(A["onset"], color="black", lw=0.5, ls=":")
log_axis(ax, [-1, 0, 1, 2])
ax.set_ylim(0.03, 4e3)
ax.set_xlim(0, 60)
ax.set_xlabel("time (s)")
ax.set_ylabel("statistic / threshold")
ax.text(A["onset"] + 1, 40, "fault", fontsize=fs.T4, ha="left", va="center")
ax.legend(loc="upper left", fontsize=fs.T4, handlelength=1.3, borderpad=0.2, labelspacing=0.12,
          handletextpad=0.3)
ax.set_title("(a) crane (cart-pole), 5% actuator loss", fontsize=fs.T2, fontweight="bold", pad=3)
# (b) detection rates
ax = axs[1]
keys = list(A["detect"])
lab_x = []
for k in keys:
    f_, v = k.split("|")
    v = float(v)
    lab_x.append({"actuator": f"{100*v:.0f}", "friction": f"{100*v:.0f}", "joint": f"{v:g}"}[f_])
x = np.arange(len(keys))
for j, n in enumerate(A["methods"]):
    y = [100 * A["detect"][k][n]["rate"] for k in keys]
    ax.plot(x + (j - 1.5) * 0.12, y, ls="none", marker="osD^"[j], ms=3.2 if j == 0 else 2.6, color=COL[n],
            mfc=COL[n] if j == 0 else "white", mew=0.7,
            label=f"{LAB[n]}, {100 * A['far_healthy'][n]:.0f}% false alarms")
grp = [(0, 3, "actuator loss (%)"), (4, 6, "friction rise (%)"), (7, 8, "joint, d")]
for a_, b_, g_ in grp:
    ax.text((a_ + b_) / 2, -36, g_, fontsize=fs.T4, ha="center", va="top")
    if b_ < len(keys) - 1:
        ax.axvline(b_ + 0.5, color="#bbbbbb", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels(lab_x, fontsize=fs.T4)
ax.set_ylim(-5, 215)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlim(-0.6, len(keys) - 0.4)
ax.set_ylabel("detected (%% of %d runs)" % A["seeds"])
ax.legend(loc="upper left", fontsize=fs.T4, ncol=1, handlelength=1.0, borderpad=0.2, labelspacing=0.12,
          handletextpad=0.3)
ax.set_title("(b) detection on %d seeds" % A["seeds"], fontsize=fs.T2, fontweight="bold", pad=3)
# (c) Silverbox, injected 2 mV offset
ax = axs[2]
t0 = float(T["B|onset"][0])
for n in [m for m in B["methods"] if m != "strong, CWS, same window"]:
    t = T[f"B|offset|0.002|{n}|t"]
    st = T[f"B|offset|0.002|{n}|s"] / B["threshold"][n]
    ax.plot(t, st, color=COL[n], lw=0.8 if n == "weak, CWS" else 0.6, label=LAB[n],
            zorder=3 if n == "weak, CWS" else 2)
ax.axhline(1.0, color="black", lw=0.6)
ax.axvline(t0, color="black", lw=0.5, ls=":")
log_axis(ax, [-2, 0, 2, 4])
ax.set_ylim(3e-3, 1e5)
ax.set_xlim(0, 52)
ax.set_xlabel("time in arrow record (s)")
ax.set_ylabel("statistic / threshold")
ax.text(t0 + 1, 0.012, "2 mV offset", fontsize=fs.T4, ha="left", va="center")
ax.legend(loc="upper left", fontsize=fs.T4, handlelength=1.3, borderpad=0.2, labelspacing=0.12,
          handletextpad=0.3, bbox_to_anchor=(0.0, 0.86))
ax.set_title("(c) Silverbox, sensor offset", fontsize=fs.T2, fontweight="bold", pad=3)
fs.save(fig, os.path.join(FIG, "fig_fault_mssp"))
print("wrote fig_fault_mssp")
