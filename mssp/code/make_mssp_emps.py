"""EMPS assets: macros, tables and the EMPS figure (Fig. 3).

Inputs (experiments_mssp/):
  results_mssp/emps_main.json            clean identification, cross-test (emps_main.py)
  results_mssp/emps_noise.jsonl          position-noise study (emps_noise.py)
  results_mssp/emps_noise_matched.jsonl  matched-filter controls (emps_noise_matched.py)
  results_mssp/fault_detect.json         fault detection with the same-window control (fault_detect.py)
Outputs:
  paper/numbers_mssp.tex, paper/tables/tab_emps.tex, paper/tables/tab_emps_noise.tex,
  paper/figures/fig_emps.pdf/.png
Run: python code/make_mssp_emps.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments_mssp"))
import ieee_fig_style as fs  # noqa: E402
import emps_lib as L  # noqa: E402
import emps_weak as W  # noqa: E402

RM = os.path.join(ROOT, "results_mssp")
PAP = os.path.join(ROOT, "paper")
TAB = os.path.join(PAP, "tables")
FIG = os.path.join(PAP, "figures")
MAC = []


def macro(name, val, fmt="%.2f"):
    assert name.isalpha(), name
    MAC.append("\\newcommand{\\%s}{%s}" % (name, fmt % val if not isinstance(val, str) else val))


# ------------------------------------------------------------------ clean identification
E = json.load(open(os.path.join(RM, "emps_main.json")))
Mo = E["models"]
ref = E["ref"]
macro("EmpsN", E["n"], "%d")
macro("EmpsNTurn", len(E["turning_points"]), "%d")
macro("EmpsRefM", ref["M"])
macro("EmpsRefFv", ref["Fv"], "%.1f")
macro("EmpsRefFc", ref["Fc"])
macro("EmpsRefOff", ref["off"])
macro("EmpsPubSimF", E["ref_sim"]["val"]["F"])
macro("EmpsPubCtv", E["ref_ctv"]["val"])
cw = Mo["CWS"]
macro("EmpsCWSM", cw["physical"]["M"])
macro("EmpsCWSFc", cw["physical"]["Fc"])
macro("EmpsCWSFvp", cw["physical"]["Fv_plus"], "%.1f")
macro("EmpsCWSFvm", cw["physical"]["Fv_minus"], "%.1f")
macro("EmpsCWSSimF", cw["sim_val"]["F"])
macro("EmpsCWSCtv", cw["ctv_val"])
macro("EmpsCWSNTerms", cw["n_terms"], "%d")
macro("EmpsCWSGap", cw["gap"])
macro("EmpsCWSRho", cw["rho"], "%.1f")
macro("EmpsJopt", cw["top"][0][1], "%.0f")
macro("EmpsJbench", cw["J_ref"]["benchmark"], "%.0f")
macro("EmpsJasym", cw["J_ref"]["asymmetric"], "%.0f")
Mcw = cw["physical"]["M"]
extra = {n: abs(cw["terms"][n]) * Mcw for n in ("z", "z^2", "s*z")}
macro("EmpsExtraMax", max(extra.values()))
macro("EmpsExtraPct", 100 * max(extra.values()) / cw["physical"]["Fc"], "%.0f")
ms = Mo["MSTLS (WSINDy)"]
macro("EmpsMSTLSSimF", ms["sim_val"]["F"])
macro("EmpsMSTLSM", ms["physical"]["M"])
ib = Mo["IDIM-LS (benchmark)"]
macro("EmpsIdimSimF", ib["sim_val"]["F"])
macro("EmpsIdimCtv", ib["ctv_val"])
ia = Mo["IDIM-LS, asymmetric friction"]
macro("EmpsIdimAsymSimF", ia["sim_val"]["F"])
macro("EmpsIdimAsymCtv", ia["ctv_val"])
macro("EmpsIdimAsymFvp", ia["physical"]["Fv_plus"], "%.1f")
macro("EmpsIdimAsymFvm", ia["physical"]["Fv_minus"], "%.1f")
macro("EmpsIdimAsymM", ia["physical"]["M"])
macro("EmpsSindySimF", Mo["SINDy (strong form)"]["sim_val"]["F"])
macro("EmpsSindyM", Mo["SINDy (strong form)"]["physical"]["M"])
macro("EmpsSindyNTerms", Mo["SINDy (strong form)"]["n_terms"], "%d")
wb = Mo["Weak LS, benchmark structure"]
macro("EmpsWbSimF", wb["sim_val"]["F"])
macro("EmpsWbM", wb["physical"]["M"])
macro("EmpsSmallWidthErr", min(E["tuning"][m]["(10, 20, 40)"]["err"] for m in
                                ("CWS", "MSTLS (WSINDy)", "Weak LS, asymmetric structure")), "%.0f")


def f1(v, d=2):
    return ("%%.%df" % d) % v


XALL = [json.loads(x) for x in open(os.path.join(RM, "emps_extra.jsonl"))]
XC = [r for r in XALL if r["sigma"] == 0.0][0]["methods"]


def xrow(name):
    """emps_extra.py record in the format of the emps_main.json models."""
    r = XC[name]
    return dict(physical=r["physical"], n_terms=len(r["terms"]), sim_val={"F": r["sim_val_F"]},
                ctv_val=r["ctv_val"])


rows = [  # name, model dict, friction model, cite
    ("IDIM-LS, benchmark model \\cite{janot2019emps}", ib, "sym."),
    ("IDIM-LS, asymmetric model \\cite{janot2019emps}", ia, "asym."),
    ("IDIM-IV, asymmetric model \\cite{janot2014generic}", xrow("IDIM-IV, asymmetric (tuned)"), "asym."),
    ("DIDIM, benchmark model \\cite{gautier2013didim}", xrow("DIDIM"), "sym."),
    ("DIDIM, asymmetric model \\cite{gautier2013didim}", xrow("DIDIM, asymmetric"), "asym."),
    ("SINDy (strong form)", Mo["SINDy (strong form)"], "selected"),
    ("Weak LS, benchmark structure", wb, "sym."),
    ("MSTLS (WSINDy loss)", ms, "selected"),
    ("\\CWS{} (ours)", cw, "selected"),
]
T = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
     "Method & Terms & $M$ & $F_c$ & $F_v^{+}$ & $F_v^{-}$ & Offset & Closed loop & Inverse \\\\",
     " & & (kg) & (N) & (N\\,s/m) & (N\\,s/m) & (N) & $e_F$ (\\%) & $e_F$ (\\%) \\\\", "\\midrule"]
best_sim = min(r[1]["sim_val"]["F"] for r in rows)
best_ctv = min(r[1]["ctv_val"] for r in rows)
GROUP = {0: "Benchmark estimators (IDIM-IV and DIDIM also simulate the closed loop with the controller)",
         5: "Sparse regression and weak-form least squares"}
for i, (name, m, _) in enumerate(rows):
    if i in GROUP:
        T += (["\\midrule"] if i else []) + ["\\multicolumn{9}{@{}l}{\\emph{%s}} \\\\" % GROUP[i]]
    p = m["physical"]
    if "Fc_plus" in p:  # IDIM asymmetric: two Coulomb levels -> mean and offset
        Fc, off = (p["Fc_plus"] + p["Fc_minus"]) / 2, (p["Fc_plus"] - p["Fc_minus"]) / 2
    else:
        Fc, off = p["Fc"], p["off"]
    fvp = p.get("Fv_plus", p.get("Fv"))
    fvm = p.get("Fv_minus", p.get("Fv"))
    sim, ctv = m["sim_val"]["F"], m["ctv_val"]
    shade = "\\rowcolor{wfsOurs}" if "ours" in name else ""
    T.append(shade + "%s & %d & %.2f & %.2f & %.1f & %.1f & $%.2f$ & %s & %s \\\\" % (
        name, m["n_terms"], p["M"], Fc, fvp, fvm, off + 0.0,
        ("\\textbf{%.2f}" if abs(sim - best_sim) < 5e-3 else "%.2f") % sim,
        ("\\textbf{%.2f}" if abs(ctv - best_ctv) < 5e-3 else "%.2f") % ctv))
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_emps.tex"), "w").write("\n".join(T) + "\n")

# ------------------------------------------------------------------ noise study
recs = [json.loads(x) for x in open(os.path.join(RM, "emps_noise.jsonl"))]
mfile = os.path.join(RM, "emps_noise_matched.jsonl")
mrecs = [json.loads(x) for x in open(mfile)] if os.path.exists(mfile) else []
mby = {(r["sigma"], r["seed"]): r for r in mrecs}
for r in recs:
    if (r["sigma"], r["seed"]) in mby:
        r["methods"].update(mby[(r["sigma"], r["seed"])]["methods"])
# the figure shows IDIM-LS tuned over the wider cut-off grid of emps_extra.py (same noise draws)
TW = "IDIM-LS, asymmetric, tuned, wide grid"
xby = {(r["sigma"], r["seed"]): r for r in XALL}
for r in recs:
    x = xby.get((r["sigma"], r["seed"]))
    if x is not None and TW in x["methods"]:
        r["methods"][TW] = x["methods"][TW]
by = defaultdict(list)
for r in recs:
    by[r["sigma"]].append(r)
SIG = sorted(by)
CORE = set(W.CORE_ASYM) - {"1"}


def stat(sg, m, key):
    v = []
    for r in by[sg]:
        if m not in r["methods"]:
            continue
        x = r["methods"][m]
        v.append(x["physical"][key] if key in ("M", "Fc", "Fv_plus", "Fv_minus") else x[key])
    return np.array(v)


NOISE_METHODS = [
    ("CWS", "\\CWS{} (ours)"),
    ("MSTLS (WSINDy)", "MSTLS (WSINDy loss)"),
    ("SINDy (strong form)", "SINDy"),
    ("SINDy, matched filter (tuned)", "SINDy, matched filter"),
    ("IDIM-LS (100 Hz)", "IDIM-LS, sym., 100\\,Hz"),
    ("IDIM-LS (tuned)", "IDIM-LS, sym., tuned"),
    ("IDIM-LS, matched filter (tuned)", "IDIM-LS, sym., matched"),
    ("IDIM-LS, asymmetric (100 Hz)", "IDIM-LS, asym., 100\\,Hz"),
    ("IDIM-LS, asymmetric (tuned)", "IDIM-LS, asym., tuned"),
    ("IDIM-LS, asymmetric, matched filter (tuned)", "IDIM-LS, asym., matched"),
    ("IDIM-LS, asymmetric, matched filter, turning-point sign (tuned)", "IDIM-LS, asym., matched, TP sign"),
]
NOISE_METHODS = [x for x in NOISE_METHODS if any(x[0] in r["methods"] for r in recs)]
SIGN = [s for s in SIG if s > 0]
T = ["\\begin{tabular}{@{}l" + "c" * len(SIGN) + "@{}}", "\\toprule",
     "$\\sigma_q$ ($\\mu$m) & " + " & ".join("%g" % (1e6 * s) for s in SIGN) + " \\\\", "\\midrule",
     "\\multicolumn{%d}{@{}l}{\\emph{Closed-loop force error $e_F$ on the cross-test record (\\%%), mean (max) over %d draws}} \\\\"
     % (len(SIGN) + 1, len(by[SIGN[0]]))]
for m, lab in NOISE_METHODS:
    cells = []
    for s in SIGN:
        v = stat(s, m, "sim_val_F")
        cells.append("--" if v.size == 0 else ("%.2f (%.2f)" % (v.mean(), v.max()) if v.mean() < 100 else
                                               "%.0f (%.0f)" % (v.mean(), v.max())))
    T.append(("\\rowcolor{wfsOurs}" if m == "CWS" else "") + lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\midrule", "\\multicolumn{%d}{@{}l}{\\emph{Mass estimate $M$ (kg), mean $\\pm$ s.d.}} \\\\" % (len(SIGN) + 1)]
for m, lab in NOISE_METHODS:
    cells = []
    for s in SIGN:
        v = stat(s, m, "M")
        cells.append("--" if v.size == 0 else "%.1f $\\pm$ %.1f" % (v.mean(), v.std()))
    T.append(("\\rowcolor{wfsOurs}" if m == "CWS" else "") + lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\midrule", "\\multicolumn{%d}{@{}l}{\\emph{Tuned smoothing parameter (most frequent choice)}} \\\\" % (len(SIGN) + 1)]
for m, lab in NOISE_METHODS:
    cells = []
    for s in SIGN:
        ch = [str(r["methods"][m]["tuned"]) for r in by[s] if m in r["methods"]]
        if not ch:
            cells.append("--")
            continue
        # most frequent choice; ties are shown as "a/b" (sorted), so the table does not depend
        # on the hash order of a set
        top = max(ch.count(v) for v in ch)
        win = sorted({v for v in ch if ch.count(v) == top},
                     key=lambda v: float(v.strip("[]").split(",")[0]))
        if win[0].startswith("["):
            c = "/".join(v.strip("[]").split(",")[0] for v in win) + "\\,ms"
        else:
            c = "/".join(v.replace(".0", "") for v in win) + ("\\,Hz" if "IDIM" in m else "")
        cells.append(c)
    T.append(lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_emps_noise.tex"), "w").write("\n".join(T) + "\n")

for s, tag in ((3e-5, "Thirty"), (1e-4, "Hundred"), (3e-4, "ThreeHundred"), (1e-3, "Thousand")):
    for m, mt in (("CWS", "CWS"), ("MSTLS (WSINDy)", "MSTLS"), ("SINDy (strong form)", "Sindy"),
                  ("SINDy, matched filter (tuned)", "SindyMatched"),
                  ("IDIM-LS (100 Hz)", "IdimHz"), ("IDIM-LS (tuned)", "IdimTuned"),
                  ("IDIM-LS, asymmetric (100 Hz)", "IdimAsymHz"), ("IDIM-LS, asymmetric (tuned)", "IdimAsymTuned"),
                  ("IDIM-LS, matched filter (tuned)", "IdimMatched"),
                  ("IDIM-LS, asymmetric, matched filter (tuned)", "IdimAsymMatched"),
                  ("IDIM-LS, asymmetric, matched filter, turning-point sign (tuned)", "IdimAsymMatchedTP")):
        v = stat(s, m, "sim_val_F")
        if v.size:
            macro("Noise" + tag + mt + "F", v.mean(), "%.2f" if v.mean() < 100 else "%.0f")
            macro("Noise" + tag + mt + "Fmax", v.max(), "%.2f" if v.max() < 100 else "%.0f")
            Mv = stat(s, m, "M")
            macro("Noise" + tag + mt + "M", Mv.mean(), "%.1f")
            macro("Noise" + tag + mt + "Msd", Mv.std(), "%.1f")
# weak-form support at each level
for s, tag in ((1e-5, "Ten"), (3e-5, "Thirty"), (1e-4, "Hundred"), (3e-4, "ThreeHundred"), (1e-3, "Thousand")):
    t = [set(r["methods"]["CWS"]["terms"]) for r in by[s]]
    macro("Noise" + tag + "CWSCore", 100 * np.mean([CORE <= x for x in t]), "%.0f")
    macro("Noise" + tag + "CWSExact", 100 * np.mean([x == CORE for x in t]), "%.0f")
macro("NoiseSeeds", len(by[1e-3]), "%d")
# turning points under noise: count and share of samples with a different switching signal
est = L.load("est")
s0, _, tp0 = W.switching_signals(est["qm"])
mis, ntp = defaultdict(list), defaultdict(list)
for s in SIGN:
    for r in by[s]:
        rng = np.random.default_rng(1000 * r["seed"] + int(round(1e7 * s)))
        q = est["qm"] + s * rng.standard_normal(est["qm"].size)
        ss, _, tp = W.switching_signals(q)
        mis[s].append(np.mean(ss != s0))
        ntp[s].append(tp.size)
macro("TPMaxMismatchPct", 100 * max(max(v) for v in mis.values()), "%.1f")
macro("TPThousandMin", min(ntp[1e-3]), "%d")
macro("TPThousandMax", max(ntp[1e-3]), "%d")
macro("TPCleanFreeUpTo", 1e6 * max(s for s in SIGN if max(ntp[s]) == len(tp0)), "%g")
macro("EmpsStroke", 1e3 * (est["qm"].max() - est["qm"].min()), "%.0f")

# ------------------------------------------------------------------ fault detection (50-seed crane study)
fd = json.load(open(os.path.join(RM, "fault_detect.json")))
A, B = fd["sim"], fd["silverbox"]
macro("FDFarSW", 100 * A["far_healthy"]["strong, CWS, same window"], "%.0f")
rates = [A["detect"][k]["strong, CWS, same window"]["rate"] for k in A["detect"] if not k.startswith("joint")]
macro("FDMaxRateSW", 100 * max(rates), "%.0f")
macro("FDActTwoRateSW", 100 * A["detect"]["actuator|0.02"]["strong, CWS, same window"]["rate"], "%.0f")
macro("FDActTwoPreSW", 100 * A["detect"]["actuator|0.02"]["strong, CWS, same window"]["prefault_alarm"], "%.0f")
macro("FDSBFarSW", 100 * B["far"]["strong, CWS, same window"]["frac"], "%.0f")


def remacro(name, val, fmt="%.2f"):
    """Override a macro of numbers_core.tex with the value of the 50-seed crane study."""
    assert name.isalpha(), name
    MAC.append("\\renewcommand{\\%s}{%s}" % (name, fmt % val if not isinstance(val, str) else val))


for n, tg in {"weak, CWS": "W", "strong, CWS": "SC", "strong, SINDy": "SS"}.items():
    remacro("FDFar" + tg, 100 * A["far_healthy"][n], "%.0f")
    rates = [A["detect"][k][n]["rate"] for k in A["detect"] if not k.startswith("joint")]
    remacro("FDMaxRate" + tg, 100 * max(rates), "%.0f")
    remacro("FDMinRate" + tg, 100 * min(rates), "%.0f")


def _dd(key, n, f="rate"):
    return A["detect"][key][n][f]


remacro("FDActTwoRate", 100 * _dd("actuator|0.02", "weak, CWS"), "%.0f")
remacro("FDActTwoDelay", _dd("actuator|0.02", "weak, CWS", "median_delay"), "%.1f")
remacro("FDActTenDelay", _dd("actuator|0.1", "weak, CWS", "median_delay"), "%.1f")
remacro("FDFricHalfRate", 100 * _dd("friction|0.5", "weak, CWS"), "%.0f")
remacro("FDFricHalfDelay", _dd("friction|0.5", "weak, CWS", "median_delay"), "%.1f")
remacro("FDJointRate", 100 * max(_dd(k, "weak, CWS") for k in A["detect"] if k.startswith("joint")), "%.0f")
remacro("FDSeeds", A["seeds"], "%d")
remacro("FDWin", A["win"], "%.1f")
remacro("FDTau", A["tau"], "%.1f")
remacro("FDSBFarLin", 100 * B["far"]["weak, linear"]["frac"], "%.1f")
remacro("FDSBFarSindy", 100 * B["far"]["strong, SINDy"]["frac"], "%.1f")
remacro("FDSBOffOneDelay", 1e3 * B["detect"]["offset|0.001"]["weak, CWS"]["median_delay"], "%.0f")
remacro("FDSBGainFiveDelay", B["detect"]["gain|0.05"]["weak, CWS"]["median_delay"], "%.1f")

with open(os.path.join(PAP, "numbers_mssp.tex"), "w") as f:
    f.write("% generated by code/make_mssp_emps.py -- do not edit\n" + "\n".join(MAC) + "\n")

# ------------------------------------------------------------------ figure
fs.apply()
COL = {"CWS": fs.OURS, "MSTLS (WSINDy)": "#7fb36f", "SINDy (strong form)": "#8a8a8a",
       "SINDy, matched filter (tuned)": "#4a4a4a",
       "IDIM-LS, asymmetric (100 Hz)": fs.RED, TW: fs.ORANGE,
       "IDIM-LS, asymmetric, matched filter (tuned)": fs.BLUE}
LAB = {"CWS": "CWS (ours)", "MSTLS (WSINDy)": "MSTLS (WSINDy loss)", "SINDy (strong form)": "SINDy",
       "SINDy, matched filter (tuned)": "SINDy, matched filter",
       "IDIM-LS, asymmetric (100 Hz)": "IDIM-LS, 100 Hz",
       TW: "IDIM-LS, tuned cut-off",
       "IDIM-LS, asymmetric, matched filter (tuned)": "IDIM-LS, matched filter"}
MK = {"CWS": "*", "MSTLS (WSINDy)": "o", "SINDy (strong form)": "s", "SINDy, matched filter (tuned)": "D",
      "IDIM-LS, asymmetric (100 Hz)": "v", TW: "^",
      "IDIM-LS, asymmetric, matched filter (tuned)": "P"}
fig = plt.figure(figsize=(fs.TEXT_W, 1.95))
gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.2, 1.0, 1.0], height_ratios=[1, 1],
                      wspace=0.46, hspace=0.12, left=0.055, right=0.995, top=0.90, bottom=0.2)
# (a) estimation record
t = est["t"]
axq = fig.add_subplot(gs[0, 0])
axF = fig.add_subplot(gs[1, 0], sharex=axq)
axq.plot(t, 1e3 * est["qm"], color="black", lw=0.6)
axF.plot(t, est["F"], color="#555555", lw=0.35)
for k in tp0:
    for ax in (axq, axF):
        ax.axvline(t[k], color=fs.OURS, lw=0.5, ls=(0, (2, 1.5)))
axq.set_ylabel("$q$ (mm)")
axF.set_ylabel("$F$ (N)")
axF.set_xlabel("time (s)")
plt.setp(axq.get_xticklabels(), visible=False)
axq.set_xlim(0, t[-1])
axq.set_title("(a) estimation record", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
# (b) identified friction law against binned data (force minus inertia, reference mass)
qf_, dq_, ddq_ = L.bandpass(est["qm"])
sl_ = slice(L.N_BORDER - 1, None)
vv, ff = dq_[sl_], (est["F"] - ref["M"] * ddq_)[sl_]
edges = np.linspace(-0.125, 0.125, 51)
idx = np.digitize(vv, edges)
vb = np.array([vv[idx == i].mean() for i in range(1, len(edges)) if np.sum(idx == i) > 20])
fb = np.array([ff[idx == i].mean() for i in range(1, len(edges)) if np.sum(idx == i) > 20])
ax = fig.add_subplot(gs[:, 1])
ax.plot(vb, fb, "o", color="#9a9a9a", ms=2.0, mew=0, label="data, binned", zorder=2)
vgrid = np.r_[np.linspace(-0.125, -1e-4, 200), np.linspace(1e-4, 0.125, 200)]
pb, pa, pc = ib["physical"], ia["physical"], cw["physical"]
f_sym = pb["Fc"] * np.sign(vgrid) + pb["Fv"] * vgrid + pb["off"]
f_asym = np.where(vgrid > 0, pa["Fc_plus"] + pa["Fv_plus"] * vgrid, -pa["Fc_minus"] + pa["Fv_minus"] * vgrid)
f_cws = pc["Fc"] * np.sign(vgrid) + np.where(vgrid > 0, pc["Fv_plus"], pc["Fv_minus"]) * vgrid + pc["off"]
for f_, c_, ls_, lab_ in ((f_sym, fs.RED, "-", "IDIM-LS, sym."),
                          (f_asym, fs.BLUE, "-", "IDIM-LS, asym."),
                          (f_cws, fs.OURS, (0, (3, 1.2)), "CWS (ours)")):
    for part in (vgrid < 0, vgrid > 0):
        ax.plot(vgrid[part], f_[part], color=c_, ls=ls_, lw=0.9 if c_ == fs.OURS else 0.7,
                label=lab_ if part[0] else None, zorder=3)
ax.axhline(0, color="black", lw=0.4)
ax.axvline(0, color="black", lw=0.4)
ax.set_xlabel("velocity $\\dot q$ (m/s)")
ax.set_ylabel("friction force (N)")
ax.set_xlim(-0.13, 0.13)
ax.set_ylim(-56, 66)
ax.legend(loc="upper left", handlelength=1.6, borderpad=0.3, labelspacing=0.2)
ax.set_title("(b) identified friction law", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
# (c) force error vs noise, (d) mass vs noise
axc = fig.add_subplot(gs[:, 2])
axd = fig.add_subplot(gs[:, 3])
xs = np.array([1e6 * s for s in SIGN])
for m in COL:
    if not any(m in r["methods"] for r in recs):
        continue
    e = np.array([stat(s, m, "sim_val_F").mean() for s in SIGN])
    Mm = np.array([stat(s, m, "M").mean() for s in SIGN])
    Msd = np.array([stat(s, m, "M").std() for s in SIGN])
    kw = dict(color=COL[m], marker=MK[m], ms=4.2 if m == "CWS" else 2.6, lw=0.9 if m == "CWS" else 0.7,
              zorder=4 if m == "CWS" else 3, label=LAB[m], mew=0.4)
    axc.plot(xs, e, **kw)
    axd.errorbar(xs, Mm, yerr=Msd, capsize=1.2, elinewidth=0.5, **kw)
axc.set_xscale("log")
axc.set_yscale("log")
fs.plain_log_ticks(axc.yaxis, [5, 10, 20, 50, 100, 200, 500])
axc.set_ylim(6.5, 800)
axc.set_xlabel("position noise $\\sigma_q$ ($\\mu$m)")
axc.set_ylabel("closed-loop force error $e_F$ (%)")
axc.set_title("(c) error vs. sensor noise", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
axd.set_xscale("log")
axd.axhspan(ref["M"] - 1, ref["M"] + 1, color="#e6e6e6", zorder=0)
axd.set_ylim(60, 120)
axd.set_xlabel("position noise $\\sigma_q$ ($\\mu$m)")
axd.set_ylabel("mass estimate $M$ (kg)")
axd.set_title("(d) mass estimate", loc="left", fontsize=fs.T2, fontweight="bold", pad=2)
for ax in (axc, axd):
    fs.plain_log_ticks(ax.xaxis, [10, 30, 100, 300, 1000])
    ax.grid(True, which="major")
h, lab = axc.get_legend_handles_labels()  # legend of (c) and (d)
fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.66, -0.035), handlelength=2.0,
           columnspacing=1.0, borderpad=0.3)
fs.save(fig, os.path.join(FIG, "fig_emps"))
print("wrote numbers_mssp.tex (%d macros), tab_emps.tex, tab_emps_noise.tex, fig_emps" % len(MAC))

# ------------------------------------------------------------------ supplement tables: faults and force estimation
FDL = {"actuator": "actuator gain loss", "friction": "trolley friction increase", "joint": "suspension-joint damping"}
FDM4 = [("weak, CWS", "\\textbf{weak, \\CWS}", "wfsOurs"), ("strong, CWS", "deriv., \\CWS", "wfsAHead"),
        ("strong, CWS, same window", "deriv., same window", "wfsAHead"), ("strong, SINDy", "deriv., SINDy", "wfsAHead")]


def _sz(f_, v):
    return {"actuator": f"{100*v:.0f}\\%", "friction": f"+{100*v:.0f}\\%", "joint": f"$d={v:g}$"}[f_]


T = [r"\begin{tabular}{@{}ll|cc|cc|cc|cc@{}}", r"\toprule",
     r"\textbf{Fault} & \textbf{Size} & " + " & ".join(
         r"\multicolumn{2}{>{\columncolor{%s}}c%s}{%s}" % (c, "|" if i < 3 else "@{}", lab)
         for i, (_, lab, c) in enumerate(FDM4)) + r" \\",
     r" & & " + " & ".join(["det. & delay"] * 4) + r" \\", r"\midrule"]
for key in A["detect"]:
    f_, v = key.split("|")
    cs = []
    for n, _, _ in FDM4:
        e_ = A["detect"][key][n]
        cs += [f"{100*e_['rate']:.0f}\\%", "--" if e_["median_delay"] is None else f"{e_['median_delay']:.1f}"]
    T.append(f"{FDL[f_]} & {_sz(f_, float(v))} & " + " & ".join(cs) + r" \\")
T.append(r"\midrule")
T.append(r"healthy records & -- & " + " & ".join(
    r"\multicolumn{2}{c%s}{%.0f\%% alarm}" % ("|" if i < 3 else "@{}", 100 * A["far_healthy"][n])
    for i, (n, _, _) in enumerate(FDM4)) + r" \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_fault_sim_mssp.tex"), "w").write("\n".join(T) + "\n")

Dd = json.load(open(os.path.join(RM, "emps_disturbance.json")))
DM = ["weak form", "derivatives, 100 Hz", "derivatives, 20 Hz"]
lv = list(Dd["levels"])
T = [r"\begin{tabular}{@{}l" + "c" * len(lv) + "@{}}", r"\toprule",
     r"$\sigma_q$ ($\mu$m) & " + " & ".join("%g" % (1e6 * float(x)) for x in lv) + r" \\", r"\midrule"]
for m in DM:
    T.append(("\\rowcolor{wfsOurs}" if m == "weak form" else "") + m.replace("weak form", "weak form, %d\\,ms" % Dd["half_width_ms"])
             + " & " + " & ".join("%.1f" % Dd["levels"][x][m]["rmse_N"] for x in lv) + r" \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_emps_force.tex"), "w").write("\n".join(T) + "\n")
MAC2 = []
MAC2.append("\\newcommand{\\DistPulseN}{%.0f}" % Dd["pulse_force_N"])
MAC2.append("\\newcommand{\\DistHalfWidth}{%d}" % Dd["half_width_ms"])
MAC2.append("\\newcommand{\\DistWeakClean}{%.1f}" % Dd["levels"]["0.0"]["weak form"]["rmse_N"])
MAC2.append("\\newcommand{\\DistDerivClean}{%.1f}" % Dd["levels"]["0.0"]["derivatives, 100 Hz"]["rmse_N"])
with open(os.path.join(PAP, "numbers_mssp.tex"), "a") as f:
    f.write("\n".join(MAC2) + "\n")
print("wrote tab_fault_sim_mssp.tex, tab_emps_force.tex")
