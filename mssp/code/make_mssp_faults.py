"""EMPS fault-study assets: macros (numbers_faults.tex), the supplementary table (tab_emps_faults.tex)
and the figure (fig_emps_faults) from results_mssp/emps_faults.json.

A run counts as a detection only if the statistic crosses the threshold after the onset and not
before it. Two threshold rules are reported. "Calibrated": 1.1 times the largest statistic on the
first halves of both records (deployable). "Equal false alarms": for each residual and noise level,
the smallest threshold that raises no more alarms on the healthy test records than the weak-form
residual raises with its calibrated threshold (a comparison of separability, not a deployable rule).
Runs share noise draws and records, so they are not independent and no binomial intervals are given."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ieee_fig_style as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(ROOT, "results_mssp", "emps_faults.json")
PAP = os.path.join(ROOT, "paper")
J = json.load(open(RES))
C = J["config"]
SIG = [str(s) for s in C["sigmas"]]
UM = {s: int(round(1e6 * float(s))) for s in SIG}
METHODS = ["weak", "same", "sames", "idimt", "idim", "kf"]
NAMEPART = {"weak": "W", "same": "S", "sames": "T", "idimt": "D", "idim": "H", "kf": "K"}
SIGPART = {"0.0": "Zero", "1e-05": "Ten", "3e-05": "Thirty", "0.0001": "Hundred"}
FKEY = {("actuator", 0.02): "ActTwo", ("actuator", 0.05): "ActFive", ("actuator", 0.1): "ActTen",
        ("viscous", 0.1): "VisTen", ("viscous", 0.25): "VisQuart", ("coulomb", 0.25): "CouQuart",
        ("coulomb", 0.5): "CouHalf", ("mass", 0.05): "MassFive", ("mass", 0.1): "MassTen"}


def runs(sig, kind, size, record=None):
    return [r for r in J["levels"][sig]["runs"] if r["kind"] == kind and abs(r["size"] - size) < 1e-12
            and (record is None or r["record"] == record)]


def rate(sig, kind, size, m, record=None):
    """Detections without an earlier false alarm, calibrated threshold."""
    rr = runs(sig, kind, size, record)
    k = int(sum(r[m]["detected"] and not r[m]["false_alarm"] for r in rr))
    return k, len(rr)


def eq_mult(sig, m):
    """Threshold multiplier giving m as many alarms on the healthy test records as the weak residual."""
    lev = J["levels"][sig]
    k = int(sum(h["alarm"] for h in lev["healthy"]["weak"]))
    hr = np.sort([h["ratio"] for h in lev["healthy"][m]])[::-1]
    return float(hr[k]) if k < hr.size else 0.0


def rate_eq(sig, kind, size, m):
    c = eq_mult(sig, m)
    rr = runs(sig, kind, size)
    k = int(sum(r[m]["peak_ratio"] > c and r[m]["pre_ratio"] <= c for r in rr))
    return k, len(rr)


def pct(f, *a):
    k, n = f(*a)
    return 100 * k / n


MAC = []


def macro(name, val, fmt="%.0f"):
    MAC.append("\\newcommand{\\%s}{%s}" % (name, val if isinstance(val, str) else fmt % val))


macro("EFHalf", C["half_ms"], "%d")
macro("EFWin", C["win_s"], "%g")
macro("EFHorizon", C["horizon_s"], "%g")
macro("EFMargin", C["margin"], "%.1f")
macro("EFSplit", C["t_split"], "%.2f")
macro("EFOnsetLo", C["onsets"][0], "%.1f")
macro("EFOnsetHi", C["onsets"][-1], "%.1f")
macro("EFSeeds", C["seeds"], "%d")
macro("EFRunsNoise", rate("0.0001", "actuator", 0.05, "weak")[1], "%d")
macro("EFRunsZero", rate("0.0", "actuator", 0.05, "weak")[1], "%d")
for s in SIG:
    lev = J["levels"][s]
    for m in METHODS:
        macro(f"EFThr{NAMEPART[m]}{SIGPART[s]}", float(np.mean(lev["thresholds"][m])), "%.1f")
        fa = [r[m]["false_alarm"] for r in lev["runs"]]
        macro(f"EFFa{NAMEPART[m]}{SIGPART[s]}", 100 * float(np.mean(fa)), "%.1f")
        h = [x["alarm"] for x in lev["healthy"][m]]
        macro(f"EFHealthy{NAMEPART[m]}{SIGPART[s]}", 100 * float(np.mean(h)), "%.1f")
        macro(f"EFHealthyN{NAMEPART[m]}{SIGPART[s]}", int(np.sum(h)), "%d")
        dets = []
        for (kind, size), fk in FKEY.items():
            k, n = rate(s, kind, size, m)
            macro(f"EF{fk}{NAMEPART[m]}{SIGPART[s]}", 100 * k / n)
            macro(f"EFEq{fk}{NAMEPART[m]}{SIGPART[s]}", pct(rate_eq, s, kind, size, m))
            dets.append(k / n)
        macro(f"EFEqMult{NAMEPART[m]}{SIGPART[s]}", eq_mult(s, m), "%.2f")
        macro(f"EFMeanDet{NAMEPART[m]}{SIGPART[s]}", 100 * float(np.mean(dets)))
        macro(f"EFMaxDet{NAMEPART[m]}{SIGPART[s]}", 100 * float(np.max(dets)))
    cut = lev.get("cutoff", [])
    if cut:
        macro(f"EFCut{SIGPART[s]}", float(np.median(cut)), "%g")
macro("EFHealthyNTot", len(J["levels"]["0.0001"]["healthy"]["weak"]), "%d")
for s_ in ("0.0", "0.0001"):
    d = [r["weak"]["delay"] for r in J["levels"][s_]["runs"]
         if r["weak"]["detected"] and r["kind"] == "actuator" and abs(r["size"] - 0.05) < 1e-12]
    macro(f"EFDelayActFiveW{SIGPART[s_]}", float(np.median(d)), "%.1f")
# largest detection rate of the tuned derivative residual over all noisy levels and faults
mx = max(100 * rate(s, kind, size, "idimt")[0] / rate(s, kind, size, "idimt")[1]
         for s in SIG[1:] for (kind, size) in FKEY)
macro("EFMaxDetDNoisy", mx)
mx = max(pct(rate_eq, s, kind, size, m) for s in SIG[1:] for (kind, size) in FKEY for m in ("idimt", "idim"))
macro("EFEqMaxDetDNoisy", mx)
macro("EFKfSmallMaxNoisy", max(pct(rate, s, k, a, "kf") for s in SIG[1:]
                               for (k, a) in (("actuator", 0.05), ("viscous", 0.1))))
LARGE = [("actuator", 0.1), ("viscous", 0.25), ("coulomb", 0.25), ("coulomb", 0.5), ("mass", 0.1)]
macro("EFEqLargeMinHundred", min(pct(rate_eq, "0.0001", k, a, m) for (k, a) in LARGE for m in ("weak", "kf")))
macro("EFKfPayMaxNoisy", max(pct(rate, s, "mass", a, "kf") for s in SIG[1:] for a in (0.05, 0.1)))
# per-record detection at 0.1 mm (calibrated threshold)
for (kind, size), fk in FKEY.items():
    for rec, tag in (("est", "E"), ("val", "P")):
        macro(f"EFRec{fk}W{tag}", pct(rate, "0.0001", kind, size, "weak", rec))
        macro(f"EFRec{fk}K{tag}", pct(rate, "0.0001", kind, size, "kf", rec))
# runs in which the weak residual and the derivative residual with turning points disagree
dif = tot = 0
for s in SIG:
    for r in J["levels"][s]["runs"]:
        a = r["weak"]["detected"] and not r["weak"]["false_alarm"]
        b = r["sames"]["detected"] and not r["sames"]["false_alarm"]
        dif += int(a != b)
        tot += 1
macro("EFDiffWT", dif, "%d")
macro("EFRunsAll", "{:,}".format(tot).replace(",", "{,}"))
# Kalman filter settings chosen by likelihood on the calibration halves
for tag, levels in (("Zero", SIG[:1]), ("Noisy", SIG[1:])):
    qv = sorted({p[0] for s in levels for p in J["levels"][s]["kf_params"]})
    assert len(qv) == 1, qv
    macro(f"EFKfQv{tag}", "$10^{%d}$" % int(np.round(np.log10(qv[0]))))
with open(os.path.join(PAP, "numbers_faults.tex"), "w") as f:
    f.write("% generated by code/make_mssp_faults.py\n" + "\n".join(MAC) + "\n")

# ------------------------------------------------------------------ supplementary table
FL = {"actuator": "actuator gain loss", "viscous": "viscous friction", "coulomb": "Coulomb friction",
      "mass": "payload mass"}
SZ = lambda k, a: (f"{100*a:.0f}\\%" if k == "actuator" else f"$+${100*a:.0f}\\%")
ML = {"weak": "W", "same": "S", "sames": "T", "idimt": "D", "kf": "K"}
cols = ["weak", "same", "sames", "idimt", "kf"]
NC = len(cols)
L = [r"\begin{tabular}{@{}ll|" + "|".join(["c" * NC] * len(SIG)) + r"@{}}", r"\toprule",
     r"\textbf{Fault} & \textbf{Size} & " + " & ".join(
         r"\multicolumn{%d}{c%s}{$\sigma_q=%d\,\mu$m}" % (NC, "|" if i < len(SIG) - 1 else "", UM[s])
         for i, s in enumerate(SIG)) + r" \\",
     r" & & " + " & ".join([" & ".join(ML[m] for m in cols)] * len(SIG)) + r" \\"]


def body(fun, title):
    L.append(r"\midrule")
    L.append(r"\multicolumn{%d}{@{}l}{\textit{%s}} \\" % (2 + NC * len(SIG), title))
    for (kind, size) in FKEY:
        row = [FL[kind], SZ(kind, size)]
        for s in SIG:
            vals = [round(pct(fun, s, kind, size, m)) for m in cols]
            best = max(vals)
            row += [("\\textbf{%d}" % v) if (v == best and v > 0) else "%d" % v for v in vals]
        L.append(" & ".join(row) + r" \\")


body(rate, "(a) Calibrated thresholds")
L.append(r"\midrule")
for lab, key in (("false alarm before onset", "fa"), ("alarm on healthy test half", "healthy")):
    row = [r"\multicolumn{2}{@{}l|}{%s}" % lab]
    for s in SIG:
        lev = J["levels"][s]
        for m in cols:
            v = np.mean([r[m]["false_alarm"] for r in lev["runs"]]) if key == "fa" else \
                np.mean([x["alarm"] for x in lev["healthy"][m]])
            row.append("%.1f" % (100 * v))
    L.append(" & ".join(row) + r" \\")
body(rate_eq, "(b) Thresholds lowered to equal alarm counts on the healthy test halves")
L += [r"\bottomrule", r"\end{tabular}"]
with open(os.path.join(PAP, "tables", "tab_emps_faults.tex"), "w") as f:
    f.write("% generated by code/make_mssp_faults.py\n" + "\n".join(L) + "\n")

# ------------------------------------------------------------------ figure
fs.apply()
STY = {"weak": (fs.OURS, "*", "weak form (CWS)", 4.4, 1.0, "-"),
       "sames": ("black", "x", "derivatives, same window, turning points", 3.0, 0.6, (0, (2, 1.5))),
       "same": (fs.BLUE, "o", "derivatives, same window", 2.6, 0.7, "-"),
       "idimt": (fs.RED, "v", "derivatives, per sample, tuned cut-off", 2.8, 0.7, "-"),
       "idim": ("#8a8a8a", "s", "derivatives, per sample, 100 Hz", 2.4, 0.7, "-"),
       "kf": (fs.ORANGE, "D", "Kalman filter innovation", 2.4, 0.7, "-")}
fig = plt.figure(figsize=(fs.TEXT_W, 1.8))
gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.38, left=0.05, right=0.995, top=0.89,
                      bottom=0.285)
# (a) statistic over threshold, one run at 100 um
tr = J["trace"]["0.0001"]
ax = fig.add_subplot(gs[0, 0])
t = np.array(tr["t"])
for m in ("idimt", "kf", "same", "weak"):
    c, mk, lab, ms, lw, ls = STY[m]
    y = np.array(tr[m]) / tr[f"thr_{m}"]
    ok = t > C["win_s"] + 0.2
    ax.plot(t[ok], y[ok], color=c, lw=0.8 if m == "weak" else 0.6, label=lab, zorder=4 if m == "weak" else 3)
ax.axhline(1, color="black", lw=0.6, ls=(0, (3, 1.5)))
ax.axvline(tr["t_on"], color="#555555", lw=0.6, ls=":")
ax.axvspan(0, C["t_split"], color="#efefef", lw=0, zorder=0)
ax.text(C["t_split"] / 2, 1.85, "calibration half", ha="center", va="center", fontsize=fs.T4)
ax.text(tr["t_on"] + 0.2, 1.85, "fault", ha="left", va="center", fontsize=fs.T4)
ax.set_xlim(0, 24.8)
ax.set_ylim(0, 2.0)
ax.set_xlabel("time (s)")
ax.set_ylabel("statistic / threshold")
ax.set_title("(a) 5% actuator loss, record P, 100 $\\mu$m", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
# (b)-(d) detection rate against position noise
x = np.arange(len(SIG))
for j, (kind, size, title) in enumerate((("actuator", 0.05, "(b) actuator gain $-$5%"),
                                         ("viscous", 0.10, "(c) viscous friction $+$10%"),
                                         ("mass", 0.05, "(d) payload mass $+$5%"))):
    ax = fig.add_subplot(gs[0, j + 1])
    for m in ("idimt", "kf", "same", "weak", "sames"):
        c, mk, lab, ms, lw, ls = STY[m]
        y = [pct(rate_eq, s, kind, size, m) for s in SIG]
        mfc = "none" if m == "sames" else c
        ax.plot(x, y, color=c, marker=mk, ms=ms, lw=lw, ls=ls, mfc=mfc, mew=0.6, label=lab,
                zorder={"weak": 4, "sames": 5}.get(m, 3))
    ax.set_xticks(x)
    ax.set_xticklabels([str(UM[s]) for s in SIG])
    ax.set_xlabel("position noise $\\sigma_q$ ($\\mu$m)", labelpad=0.5)
    ax.set_ylim(-5, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    if j == 0:
        ax.set_ylabel("detected, equal alarms (%)")
    ax.grid(True, axis="y")
    ax.set_title(title, loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
h, lab = ax.get_legend_handles_labels()
order = [lab.index(STY[m][2]) for m in ("weak", "sames", "same", "kf", "idimt")]
fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.2, borderpad=0.3)
fs.save(fig, os.path.join(PAP, "figures", "fig_emps_faults"))
print("wrote numbers_faults.tex (%d macros), tab_emps_faults.tex, fig_emps_faults" % len(MAC))
