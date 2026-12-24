"""Fig. 1: why some systems can be identified from positions alone.

(a) The two test cases: a cart-pole (flat kinetic metric, the center-of-mass relation exists in
    the derivative-free class) and a double pendulum (curved metric, no relation).
(b) The criterion of Theorem 1: Gaussian curvature of the kinetic-energy metric, computed
    symbolically (results_core/fig1_curvature.json, experiments_core/fig1_curvature.py).
(c) Consequence on noise-free simulations: smallest relative weak-form residual with s terms
    (results_core/mech_systems.jsonl).
(d) Consequence on measured records (Schmidt and Lipson): flat coupled carts versus the curved
    double pendulum, with and without the velocity-dependent Euler-Lagrange terms
    (results_core/real_mech.json).
Run: python code/make_fig_teaser_core.py  (writes paper/figures/fig_teaser_core.pdf/.png)"""
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arc

import ieee_fig_style as fs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "paper", "figures")
RT = os.path.join(ROOT, "results_core")

fs.apply()
plt.rcParams["font.family"] = ["STIXGeneral", "DejaVu Serif"]    # DejaVu only for super/subscripts
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
FLAT, CURVED = fs.OURS, fs.RED
FLAT_BG, CURVED_BG = "#e3f1e5", "#f8e1e1"


def pow10(e):
    return "1" if e == 0 else "10" + str(e).translate(SUP)


def log_axis(axis, exps):
    axis.set_ticks([10.0 ** e for e in exps])
    axis.set_ticklabels([pow10(e) for e in exps])
    axis.set_minor_formatter(plt.NullFormatter())


mech = {}
for fn in ("mech_systems.jsonl", "mech_systems_coupled.jsonl"):
    for line in open(os.path.join(RT, fn)):
        r = json.loads(line)
        mech[(r["system"], r["target"])] = r["floor"]
real = json.load(open(os.path.join(RT, "real_mech.json")))
curv = json.load(open(os.path.join(RT, "fig1_curvature.json")))

W, H = fs.TEXT_W, 1.95
fig = plt.figure(figsize=(W, H))
PX = [(0.02, 2.02), (2.56, 1.30), (4.27, 1.22), (5.92, 1.22)]
PY, PH = 0.36, 1.30


def axes(i, draw=False):
    x, w = PX[i]
    ax = fig.add_axes([x / W, PY / H, w / W, PH / H])
    if draw:
        ax.set_xlim(0, w); ax.set_ylim(0, PH); ax.axis("off")
    return ax


def title(ax, s):
    ax.set_title(s, fontsize=fs.T2, fontweight="bold", pad=3)


# ---------------------------------------------------------------- (a) the two systems
ax = axes(0, draw=True)
w0 = PX[0][1]
for x0, bg, ec in ((0.02, FLAT_BG, FLAT), (1.03, CURVED_BG, CURVED)):
    ax.add_patch(FancyBboxPatch((x0, 0.02), 0.97, PH - 0.06, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=bg, ec=ec, lw=0.7))
lw, ink = 0.9, "#1f242b"
# cart-pole (pendulum hanging below the cart, as simulated)
ty = 0.80
ax.plot([0.10, 0.91], [ty, ty], color=ink, lw=0.8)                  # rail
cx, cw, ch = 0.40, 0.30, 0.15
ax.add_patch(Rectangle((cx - cw / 2, ty + 0.035), cw, ch, fc="white", ec=ink, lw=lw))
for xw in (cx - 0.09, cx + 0.09):
    ax.add_patch(Circle((xw, ty + 0.018), 0.018, fc="white", ec=ink, lw=0.7))
piv = (cx, ty + 0.035 + ch / 2)
th = np.deg2rad(32)
L = 0.47
bob = (piv[0] + L * np.sin(th), piv[1] - L * np.cos(th))
ax.plot([piv[0], bob[0]], [piv[1], bob[1]], color=ink, lw=lw)
ax.add_patch(Circle(bob, 0.035, fc="#9a9a9a", ec=ink, lw=0.7))
ax.add_patch(Circle(piv, 0.012, fc=ink, ec=ink))
ax.plot([piv[0], piv[0]], [piv[1], piv[1] - 0.24], color=ink, lw=0.4, ls=":")
ax.add_patch(Arc(piv, 0.30, 0.30, theta1=270, theta2=270 + 32, color=ink, lw=0.5))
ax.text(piv[0] + 0.05, piv[1] - 0.20, "θ", fontsize=fs.T3, ha="left", va="center", style="italic")
ax.annotate("", xy=(cx + cw / 2 + 0.17, piv[1] + 0.02), xytext=(cx + cw / 2 + 0.01, piv[1] + 0.02),
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=ink, mutation_scale=5))
ax.text(cx + cw / 2 + 0.18, piv[1] + 0.02, "F", fontsize=fs.T3, ha="left", va="center", style="italic")
ax.annotate("", xy=(cx - cw / 2, ty + 0.11), xytext=(0.12, ty + 0.11),
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ink, mutation_scale=4))
ax.text(0.17, ty + 0.13, "x", fontsize=fs.T3, ha="center", va="bottom", style="italic")
ax.text(0.505, PH - 0.13, "cart-pole", fontsize=fs.T3, ha="center", va="center", fontweight="bold")
ax.text(0.505, 0.27, "flat metric", fontsize=fs.T3, ha="center", va="center", fontweight="bold", color=FLAT)
ax.text(0.505, 0.15, r"$\ddot w = F - c\,\dot x$", fontsize=fs.T3, ha="center", va="center")
ax.text(0.505, 0.06, r"$w = (m_c{+}m_p)\,x + m_p l\,\sin\theta$", fontsize=fs.T4, ha="center", va="center")
# double pendulum
p0 = (1.515, 1.02)
ax.plot([p0[0] - 0.22, p0[0] + 0.22], [p0[1], p0[1]], color=ink, lw=0.6)
for xh in np.arange(p0[0] - 0.20, p0[0] + 0.22, 0.06):
    ax.plot([xh, xh + 0.035], [p0[1], p0[1] + 0.035], color=ink, lw=0.4)
a1, a2, L1, L2 = np.deg2rad(28), np.deg2rad(-18), 0.31, 0.28
p1 = (p0[0] + L1 * np.sin(a1), p0[1] - L1 * np.cos(a1))
p2 = (p1[0] + L2 * np.sin(a2), p1[1] - L2 * np.cos(a2))
ax.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], color=ink, lw=lw)
for p_, r_ in ((p1, 0.033), (p2, 0.033)):
    ax.add_patch(Circle(p_, r_, fc="#9a9a9a", ec=ink, lw=0.7))
ax.add_patch(Circle(p0, 0.012, fc=ink, ec=ink))
ax.plot([p0[0], p0[0]], [p0[1], p0[1] - 0.22], color=ink, lw=0.4, ls=":")
ax.add_patch(Arc(p0, 0.28, 0.28, theta1=270, theta2=270 + 28, color=ink, lw=0.5))
ax.text(p0[0] - 0.03, p0[1] - 0.15, "θ₁", fontsize=fs.T3, ha="right", va="center", style="italic")
ax.plot([p1[0], p1[0]], [p1[1], p1[1] - 0.20], color=ink, lw=0.4, ls=":")
ax.add_patch(Arc(p1, 0.26, 0.26, theta1=270 - 18, theta2=270, color=ink, lw=0.5))
ax.text(p1[0] + 0.03, p1[1] - 0.15, "θ₂", fontsize=fs.T3, ha="left", va="center", style="italic")
ax.text(1.515, PH - 0.13, "double pendulum", fontsize=fs.T3, ha="center", va="center", fontweight="bold")
ax.text(1.515, 0.27, "curved metric", fontsize=fs.T3, ha="center", va="center",
        fontweight="bold", color=CURVED)
ax.text(1.515, 0.15, "every coordinate keeps", fontsize=fs.T4, ha="center", va="center")
ax.text(1.515, 0.06, "a velocity-squared term", fontsize=fs.T4, ha="center", va="center")
title(ax, "(a) two systems, positions only")

# ---------------------------------------------------------------- (b) curvature
ax = axes(1)
ang = np.array(curv["angle"])
ax.axhline(0, color="#999999", lw=0.5)
ax.plot(ang, curv["K_double"], color=CURVED, lw=1.0, label="double pendulum")
ax.plot(ang, curv["K_cartpole"], color=FLAT, lw=1.3, label="cart-pole")
ax.set_xlim(-np.pi, np.pi)
ax.set_xticks([-np.pi, 0, np.pi])
ax.set_xticklabels(["−π", "0", "π"])
ax.set_ylim(-1.35, 1.9)
ax.set_xlabel("angle θ or θ₁−θ₂ (rad)")
ax.set_ylabel("Gaussian curvature (1/kg m²)")
ax.legend(loc="upper center", ncol=1, handlelength=1.2, borderpad=0.2, labelspacing=0.15,
          handletextpad=0.3)
title(ax, "(b) curvature of the metric")

# ---------------------------------------------------------------- (c) simulation, noise-free
ax = axes(2)
s = np.arange(1, 9)
lines = [(("cart-pole with cart friction", "cart (D2[x])"), "cart-pole, cart", FLAT, "-", "o"),
         (("double pendulum", "link 1 (D2[th1])"), "double pend., θ₁", CURVED, "--", "s"),
         (("double pendulum", "link 2 (D2[th2])"), "double pend., θ₂", "#e08a8a", "--", "s")]
for key, lab, col, ls, mk in lines:
    ax.semilogy(s, np.maximum(mech[key], 1e-8), ls=ls, marker=mk, ms=2.2, color=col, lw=1.0, label=lab)
log_axis(ax.yaxis, [-6, -4, -2, 0])
ax.set_ylim(3e-7, 4)
ax.set_xticks([1, 3, 5, 7])
ax.set_xlabel("terms s")
ax.set_ylabel("relative residual floor")
ax.legend(loc="lower left", handlelength=1.6, borderpad=0.2, labelspacing=0.15, handletextpad=0.3)
title(ax, "(c) simulated, noise-free")

# ---------------------------------------------------------------- (d) measured records
ax = axes(3)
dp = real["double_pendulum_trial0"]["res"]
cc = real["coupled_carts"]["res"]
ax.semilogy(s, cc["x1"]["floor"], "-", marker="o", ms=2.2, color=FLAT, lw=1.0, label="coupled carts")
ax.semilogy(s, dp["th1|D"]["floor"], "--", marker="s", ms=2.2, color=CURVED, lw=1.0,
            label="double pend.")
ax.semilogy(s, dp["th1|D+velocity"]["floor"], "-", marker="^", ms=2.4, color=CURVED, lw=1.0,
            label="+ velocity terms")
log_axis(ax.yaxis, [-2, -1, 0])
ax.set_ylim(6e-3, 1.5)
ax.set_xticks([1, 3, 5, 7])
ax.set_xlabel("terms s")
ax.set_ylabel("relative residual floor")
ax.legend(loc="upper right", handlelength=1.6, borderpad=0.2, labelspacing=0.15, handletextpad=0.3)
title(ax, "(d) measured records")

fs.save(fig, os.path.join(FIG, "fig_teaser_core"))
print("wrote fig_teaser_core")
