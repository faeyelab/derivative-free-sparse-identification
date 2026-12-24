"""Fig. 2: the CWS pipeline, run on the measured Silverbox record.

Top: the four stages as boxes with arrows, and what Theorems 1 and 2 govern.
Below each stage, the real quantity it produces (results_core/fig2_silverbox.*, written by
experiments_core/fig2_data.py):
  (a) a 0.3 s stretch of the measured output and input, with one bump test function per
      half-width chosen on validation;
  (b) the rows of the weak-form target and design for those test functions, each column
      scaled to its largest entry, selected columns marked;
  (c) the exact search: smallest criterion J for each support size, the certified optimum,
      the pilot, and the noise scale and penalty;
  (d) free-run simulation from the measured input on the unseen arrow record.
The selected relation is printed under the panels.
Run: python code/make_fig_pipeline_core.py  (writes paper/figures/fig_pipeline_core.pdf/.png)"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import ieee_fig_style as fs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "paper", "figures")
RT = os.path.join(ROOT, "results_core")

D = np.load(os.path.join(RT, "fig2_silverbox.npz"))
I = json.load(open(os.path.join(RT, "fig2_silverbox.json")))
SB = json.load(open(os.path.join(RT, "silverbox.json")))
assert abs(I["rmse_cws"] - SB["models"]["CWS"]["arrow"]) < 1e-9          # same model as the Silverbox table
assert abs(I["rmse_lin"] - SB["models"]["linear second order"]["arrow"]) < 1e-9
assert abs(I["rmse_sindy"] - SB["models"]["SINDy (strong form)"]["arrow"]) < 1e-9

fs.apply()
plt.rcParams["font.family"] = ["STIXGeneral", "DejaVu Serif"]   # DejaVu only for superscript 4-9
W, H = fs.TEXT_W, 2.30
cv = fs.Canvas(W, H)
fig = cv.fig

# ---------------------------------------------------------------- panel geometry (inches)
PX = [(0.40, 1.42), (2.22, 1.30), (3.98, 1.36), (5.74, 1.38)]   # (left, width)
PY, PH = 0.38, 1.10                                              # bottom, height
BOX_Y, BOX_H = 1.78, 0.38


def axes(i):
    x, w = PX[i]
    return fig.add_axes([x / W, PY / H, w / W, PH / H])


# ---------------------------------------------------------------- stage boxes
stages = [("Position record $y$, input $u$", fs.ROLE["input"]),
          ("Weak-form design $b,\\tilde A$\ntarget and atoms from Theorem 1", fs.ROLE["head"]),
          ("Pilot, noise model $\\hat\\nu$,\nexact search of $J$ (Theorem 2)", fs.ROLE["encoder"]),
          ("Pruning, CLS intervals,\nfree-run simulation", fs.ROLE["decoder"])]
boxes = []
for (x, w), (lab, (fc, ec)) in zip(PX, stages):
    boxes.append(cv.box(x - 0.12, BOX_Y, w + 0.16, BOX_H, fc, ec, label=lab, lw=0.8, size=fs.T4))
for a, b in zip(boxes[:-1], boxes[1:]):
    cv.arrow(cv.right(a), cv.left(b))
for i, (x, w) in enumerate(PX):
    cv.text(x - 0.12, PY + PH + 0.15, f"({'abcd'[i]})", size=fs.T1, bold=True, ha="left")

# ---------------------------------------------------------------- (a) record + test functions
ax = axes(0)
tt_all = D["tt"] * 1e3
c0 = len(tt_all) // 2
half = int(round(0.06 * 610.35))
lead = int(round(0.036 * 610.35))                     # bumps left of center, label on the right
win = slice(c0 - lead, c0 - lead + 2 * half + 1)
tt = tt_all[win] - tt_all[win][0]
y, u = D["yseg"][win] * 1e3, D["useg"][win] * 1e3
ax.plot(tt, u, color="#9a9a9a", lw=0.6, label="input $u$")
ax.plot(tt, y, color="black", lw=0.6, marker="o", ms=1.0, label="output samples $y$")
lo, hi = min(y.min(), u.min()), max(y.max(), u.max())
span = hi - lo
base = lo - 0.75 * span
cols = [fs.BLUE, fs.ORANGE, fs.GREEN]
for k, (m, p) in enumerate(zip(D["widths"], D["psi"])):
    pk = p[win]
    ax.fill_between(tt, base, base + 0.6 * span * pk, color=cols[k], alpha=0.22, lw=0)
    ax.plot(tt, base + 0.6 * span * pk, color=cols[k], lw=0.6)
ax.text(tt[-1] - 1, base + 0.03 * span, "test functions $\\psi$,\nhalf-widths\n" +
        ", ".join(str(int(m)) for m in D["widths"]) + " samples", fontsize=fs.T4, ha="right", va="bottom")
ax.set_ylim(base - 0.04 * span, hi + 0.42 * span)
ax.set_xlim(tt[0], tt[-1])
ax.set_yticks([v for v in range(-400, 401, 100) if lo - 0.05 * span <= v <= hi + 0.05 * span])
ax.set_xlabel("time (ms)")
ax.set_ylabel("voltage (mV)")
ax.legend(loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.5, borderpad=0.2,
          handletextpad=0.3, fontsize=fs.T4)

# ---------------------------------------------------------------- (b) design rows
ax = axes(1)
LAB = {"D1[y]": r"$\dot y$", "D1[y^2/2]": r"$y\dot y$", "D1[y^3/3]": "y\u00b2\u1e8f", "1": "1",
       "y": "y", "y^2": "y\u00b2", "y^3": "y\u00b3", "y^4": "y\u2074", "y^5": "y\u2075", "u": "u",
       "D1[u]": r"$\dot u$"}
M = np.column_stack([D["bd"], D["Ad"]])
M = M / np.maximum(np.abs(M).max(0), 1e-300)
cmap = LinearSegmentedColormap.from_list("div", ["#1d5591", "#ffffff", "#9e2424"])
ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, M, cmap=cmap, vmin=-1, vmax=1,
              shading="flat", edgecolors="none", rasterized=False)
names = ["b"] + I["names"]
ax.set_xticks(range(len(names)))
ax.set_xticklabels([r"$\ddot y$"] + [LAB[n] for n in I["names"]], rotation=90)
for tl in ax.get_xticklabels():
    if "$" not in tl.get_text() and tl.get_text() != "1":
        tl.set_fontstyle("italic")
ax.set_yticks([0, M.shape[0] - 1])
ax.set_yticklabels(["1", str(M.shape[0])])
ax.set_ylabel("test function (row)")
ax.axvline(0.5, color="black", lw=0.8)
sel = set(I["coef"])
for j, n in enumerate(I["names"]):
    if n in sel:
        ax.plot(j + 1, -1.6, marker="v", ms=3.2, color=fs.OURS, clip_on=False)
ax.set_ylim(M.shape[0] - 0.5, -0.5)
ax.set_xlabel("target and library columns", labelpad=1.0)

# ---------------------------------------------------------------- (c) exact search
ax = axes(2)
s = np.arange(1, 9)
J = np.array(I["J_s"])
ax.plot(s, J, color="black", lw=0.7, marker="o", ms=2.4, label="best $J$ at size $s$")
so = len(I["opt"])
ax.plot([so], [I["J_opt"]], marker="*", ms=8, color=fs.OURS, ls="none", label="certified optimum")
ax.plot([len(I["pilot"])], [I["J_pilot"]], marker="s", ms=3.2, mfc="white", mec="black",
        ls="none", label="pilot")
ax.set_yscale("log")
ax.set_yticks([1e3, 1e4, 1e5])
ax.set_yticklabels(["10\u00b3", "10\u2074", "10\u2075"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks(range(1, 10))
ax.set_xlim(0.5, 9.5)
ax.set_xlabel("support size $s$")
ax.set_ylabel("criterion $J$")
ax.legend(loc="upper right", handlelength=1.0, borderpad=0.25, handletextpad=0.4)
# between the legend and the flat tail of the curve, clear of the plotted line
ax.text(0.97, 0.33, f"gap to runner-up {I['gap']:.1f}\n"
        f"$\\hat\\sigma={1e3 * I['sigma_hat']:.1f}$ mV, $\\rho={I['rho']:.1f}$",
        transform=ax.transAxes, fontsize=fs.T4, ha="right", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
ax.grid(True, axis="y")

# ---------------------------------------------------------------- (d) free-run simulation
ax = axes(3)
FS_ = 610.35
ya = D["ya"] * 1e3
L = int(round(1.0 * FS_))                              # 1 s running window
k = np.ones(L) / L
rms = lambda v: np.sqrt(np.convolve(v ** 2, k, mode="valid"))
ts = (np.arange(len(ya) - L + 1) + L / 2) / FS_
ax.fill_between(ts, 0.08, rms(ya), color="#e6e6e6", lw=0, label="output level")
for key, lab, col, ls in (("sim_lin", "linear", fs.ORANGE, "-"),
                          ("sim_sindy", "SINDy, strong form", fs.BLUE, "-"),
                          ("sim_cws", "CWS", fs.OURS, "-")):
    ax.plot(ts, rms(D[key] * 1e3 - ya), color=col, lw=0.8, ls=ls, label=lab)
tx = D["n_noex"] / FS_
ax.axvline(tx, color="black", lw=0.5, ls=":")
# left of the dotted line, below the error curves, with an arrow toward the region it names
ax.text(tx - 0.8, 0.12, "beyond training\namplitude \u2192", fontsize=fs.T4, ha="right", va="bottom")
ax.set_yscale("log")
fs.plain_log_ticks(ax.yaxis, [0.1, 1, 10, 100])
ax.set_ylim(0.08, 900)
ax.set_xlim(0, ts[-1])
ax.set_xlabel("time, arrow test record (s)")
ax.set_ylabel("running RMS error (mV)")
ax.legend(loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.5, borderpad=0.2,
          handletextpad=0.3, fontsize=fs.T4)

fs.save(fig, os.path.join(FIG, "fig_pipeline_core"))
print("wrote fig_pipeline_core")
