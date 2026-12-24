"""Numbers, tables and figures of the paper (certified weak-form selection).

Reads
  ../wfsel_core/results/{main_grid,parity_grid,ablation_grid}.jsonl  baselines, pilot
  results_base/selector*.jsonl, coverage_base_map_*  selectors on the identical design, pilot coverage
  results_core/*                                  certified selector, theory, mechanics, lab
Writes
  paper/numbers_core.tex, paper/tables/tab_{main_core,paired_core,theorem,flat,coverage_core}.tex,
  paper/figures/fig_teaser_core.{pdf,png}
Run:  python code/make_core_assets.py"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ieee_fig_style as fs  # noqa: E402
import base_coverage as RC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CORE = os.environ.get("WFS_CORE", os.path.join(os.path.dirname(ROOT), "wfsel_core"))
RES = os.path.join(CORE, "results")
RB = os.path.join(ROOT, "results_base")
RT = os.path.join(ROOT, "results_core")
PAP = os.path.join(ROOT, "paper")
TAB = os.path.join(PAP, "tables")
FIG = os.path.join(PAP, "figures")
RNG = np.random.default_rng(20261125)
MAC = {}

GROUPS = ["second_order", "canonical", "extra_first", "stiff_driven", "conservation"]
GSHORT = {"second_order": "2nd-ord.", "canonical": "Canon.", "extra_first": "1st-ord.",
          "stiff_driven": "Stiff/f.", "conservation": "Cons.-law"}
GCOUNT = {"second_order": 3, "canonical": 4, "extra_first": 8, "stiff_driven": 2,
          "conservation": 3}
SIG = [0.0, 1e-3, 1e-2, 5e-2]
SYSNAME = {"spring_mass_damper": "spring--mass damper", "simple_pendulum": "simple pendulum",
           "pendulum_drag": "pendulum with drag", "linear_damped_osc": "linear damped oscillator",
           "cubic_damped_osc": "cubic damped oscillator", "lorenz": "Lorenz", "hopf": "Hopf",
           "van_der_pol": "van der Pol", "fitzhugh_nagumo": "FitzHugh--Nagumo",
           "lotka_volterra": "Lotka--Volterra", "hindmarsh_rose": "Hindmarsh--Rose",
           "selkov": "Sel'kov", "brusselator": "Brusselator", "morris_lecar": "Morris--Lecar",
           "roessler": "R\\\"ossler", "oregonator": "Oregonator", "driven_duffing": "driven Duffing",
           "var_inertia_cubic": "cubic variable inertia", "var_mass_linear": "variable mass",
           "inertia_pendulum": "inertia pendulum"}
DISP = {"SINDy": "SINDy", "WeakSINDy": "WSINDy", "SINDy-PI": "SINDy-PI", "SR3": "SR3",
        "E-SINDy": "E-SINDy", "ARGOS": "ARGOS", "NODE+d": "NODE+d",
        "WeakSINDy-poly": "WSINDy-poly", "SINDy-par": "SINDy-par",
        "WeakSINDy-par": "WSINDy-par", "WeakSINDy+deriv": "WSINDy-full",
        "STLSQ-EBIC": "STLSQ--EBIC", "MSTLS+refine": "MSTLS",
        "MSTLS-WENDy+refine": "MSTLS--WENDy", "Pilot": "Pilot", "CWS": "CWS"}
EXTERNAL = ["SINDy", "WeakSINDy", "SINDy-PI", "SR3", "E-SINDy", "ARGOS", "NODE+d"]
GRADED = ["WeakSINDy-poly", "SINDy-par", "WeakSINDy-par", "WeakSINDy+deriv"]
SELECT = ["STLSQ-EBIC", "MSTLS+refine", "MSTLS-WENDy+refine"]


def macro(name, val, fmt="%.2f"):
    MAC[name] = fmt % val if isinstance(val, (float, np.floating, int, np.integer)) \
        and "%" in fmt else str(val)


def jl(pattern):
    out = []
    for fn in sorted(glob.glob(pattern)):
        with open(fn) as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    out.append(r)
    return out


def dedupe(rows, keys=("system", "sigma", "seed", "eq", "method")):
    seen, out = set(), []
    for r in rows:
        k = tuple(r.get(x) for x in keys)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


# ------------------------------------------------------------------------ data
main = jl(os.path.join(RES, "main_grid.jsonl"))
par = jl(os.path.join(RES, "parity_grid.jsonl"))
abl = jl(os.path.join(RES, "ablation_grid.jsonl"))
sel = dedupe(jl(os.path.join(RB, "selector.jsonl")) + jl(os.path.join(RB, "selector_s*.jsonl")))
for m_ in SELECT:
    assert sum(r["method"] == m_ for r in sel) == 740, (m_, sum(r["method"] == m_ for r in sel))
bench = jl(os.path.join(RT, "bench_cert_s*.jsonl"))
bcoef = {(r["system"], r["sigma"], r["seed"], r["eq"]): r for r in jl(os.path.join(RT, "bench_coef_s*.jsonl"))}
thcov = jl(os.path.join(RT, "theorycov_s*.jsonl"))
thclean = jl(os.path.join(RT, "theory_clean_s*.jsonl"))
GROUP_OF = {r["system"]: r["group"] for r in main}

rows = [r for r in main if r["method"] in EXTERNAL]
rows += [r for r in par if r["method"] in GRADED]
rows += [r for r in sel if r["method"] in SELECT]
rows += [dict(r, method="Pilot") for r in abl if r["method"] == "WFS-MAP"]
for r in bench:
    k = (r["system"], r["sigma"], r["seed"], r["eq"])
    ce = bcoef.get(k, {}).get("cert_coef_err", np.nan)
    if k in bcoef:
        assert abs(bcoef[k]["cert_f1"] - r["cert_f1"]) < 1e-12, k   # same selection
    rows.append(dict(system=r["system"], group=r["group"], sigma=r["sigma"], seed=r["seed"],
                     eq=r["eq"], method="CWS", f1=r["cert_f1"], coef_err=ce))
for r in rows:
    r.setdefault("group", GROUP_OF.get(r["system"]))
# check: the recomputed pilot equals the stored one
pilot_old = {(r["system"], r["sigma"], r["seed"], r["eq"]): r["f1"] for r in abl if r["method"] == "WFS-MAP"}
mism = [k for r in bench for k in [(r["system"], r["sigma"], r["seed"], r["eq"])]
        if abs(pilot_old[k] - r["f1_primary"]) > 1e-12]
assert not mism, mism[:5]
macro("NSysT", len(set(r["system"] for r in bench)), "%d")


def per_sss(rr, key="f1"):
    """{system: {seed: mean over equations and noise levels in rr}}."""
    acc = defaultdict(lambda: defaultdict(list))
    tmp = defaultdict(list)
    for r in rr:
        tmp[(r["system"], r["sigma"], r["seed"])].append(r[key])
    for (s, _, sd), v in tmp.items():
        acc[s][sd].append(np.mean(v))
    return {s: {sd: float(np.mean(v)) for sd, v in d.items()} for s, d in acc.items()}


def sysw(rr, key="f1"):
    ps = per_sss(rr, key)
    return float(np.mean([np.mean(list(d.values())) for d in ps.values()])) if ps else np.nan


def cluster_ci(diffs, B=10000):
    sy = list(diffs)
    arr = [np.atleast_1d(np.asarray(diffs[s], dtype=float)) for s in sy]
    point = float(np.mean([a.mean() for a in arr]))
    bs = np.empty(B)
    for b in range(B):
        pick = RNG.integers(0, len(sy), len(sy))
        bs[b] = np.mean([arr[i][RNG.integers(0, arr[i].size, arr[i].size)].mean() for i in pick])
    return point, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def paired(a, b, sigmas=None):
    ra = [r for r in rows if r["method"] == a and (sigmas is None or r["sigma"] in sigmas)]
    rb = [r for r in rows if r["method"] == b and (sigmas is None or r["sigma"] in sigmas)]
    pa, pb = per_sss(ra), per_sss(rb)
    diffs = {s: np.array([pa[s][sd] - pb[s][sd] for sd in sorted(pa[s]) if sd in pb.get(s, {})])
             for s in pa if s in pb}
    return cluster_ci(diffs)


def f2(v):
    return f"{v:.2f}"


def sgn(v, d=2):
    s = f"{v:+.{d}f}"
    return s.replace("+0.", "+.").replace("-0.", "-.") if abs(v) < 1 else s


# ------------------------------------------------------------- main table
methods = EXTERNAL + GRADED + SELECT + ["Pilot", "CWS"]
cells = {}
for m in methods:
    rr = [r for r in rows if r["method"] == m]
    row = [sysw([r for r in rr if r["group"] == g]) for g in GROUPS] + [sysw(rr)]
    ce = [r["coef_err"] for r in rr if r.get("coef_err") is not None and np.isfinite(r["coef_err"])]
    row.append(float(np.median(ce)) if ce else np.nan)
    cells[m] = row
best = [max(cells[m][j] for m in methods) for j in range(6)]
best_err = min(cells[m][6] for m in methods if np.isfinite(cells[m][6]))


def fmt_err(v):
    if not np.isfinite(v):
        return "--"
    if v >= 0.01:
        return f"{v:.{max(2, 1 - math.floor(math.log10(v)))}f}"
    e = int(math.floor(math.log10(v)))
    return f"${v / 10 ** e:.0f}{{\\times}}10^{{{e}}}$"


def bold(s, on):
    if not on:
        return s
    return r"\textbf{\boldmath" + s + "}" if "$" in s else r"\textbf{" + s + "}"


def cell(m, j):
    v = cells[m][j]
    if j == 6:
        return bold(fmt_err(v), np.isfinite(v) and v == best_err)
    return bold(f2(v), v == best[j])


L = [r"\begin{tabular}{@{}l" + "c" * 5 + "|cc@{}}", r"\toprule",
     r"\multirow{2}{*}{\textbf{Method}} & "
     r"\multicolumn{5}{>{\columncolor{wfsAHead}}c|}{\textbf{Support F1 by group}} & "
     r"\multicolumn{2}{>{\columncolor{wfsBHead}}c}{\textbf{All 20 systems}} \\",
     r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
     " & " + " & ".join(f"{GSHORT[g]} ({GCOUNT[g]})" for g in GROUPS) + r" & F1 & Err. \\",
     r"\midrule"]
for title, ms in (("External baselines, state library", EXTERNAL),
                  ("Our library and pruning", GRADED),
                  ("Other selectors on the identical design", SELECT)):
    L.append(r"\multicolumn{8}{@{}l}{\emph{" + title + r"}} \\")
    for m in ms:
        L.append(DISP[m] + " & " + " & ".join(cell(m, j) for j in range(7)) + r" \\")
    L.append(r"\midrule")
L.append("Pilot (sampler) & " + " & ".join(cell("Pilot", j) for j in range(7)) + r" \\")
L.append(r"\rowcolor{wfsOurs}\textbf{\CWS{} (ours)} & " + " & ".join(cell("CWS", j) for j in range(7)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_main_core.tex"), "w").write("\n".join(L) + "\n")
macro("CWSAll", cells["CWS"][5])
macro("PilotAll", cells["Pilot"][5])
best_ext = max(EXTERNAL, key=lambda m: cells[m][5])
macro("BestExtNameT", DISP[best_ext], "%s")
macro("BestExtFOneT", cells[best_ext][5])
macro("WSParAllT", cells["WeakSINDy-par"][5])
macro("CWSErr", fmt_err(cells["CWS"][6]), "%s")
macro("PilotErr", fmt_err(cells["Pilot"][6]), "%s")

# F1 by noise level
for sg, tag in zip(SIG, ("Zero", "Milli", "Centi", "Five")):
    for m, nm in (("CWS", "CWS"), ("Pilot", "PrimOld")):
        macro(nm + tag, sysw([r for r in rows if r["method"] == m and r["sigma"] == sg]))
macro("PrimOldFiveTxt", MAC["PrimOldFive"], "%s")
macro("CWSFiveTxt", MAC["CWSFive"], "%s")

# ------------------------------------------------------------- paired table
PAIR = [("Pilot", "Pilot"), ("MSTLS-WENDy+refine", "MSTLS--WENDy"), ("STLSQ-EBIC", "STLSQ--EBIC"),
        ("WeakSINDy-par", "WSINDy-par"), (best_ext, DISP[best_ext])]
cols = [("All", None), ("$0$", [0.0]), ("$10^{-3}$", [1e-3]), ("$10^{-2}$", [1e-2]), ("$5{\\times}10^{-2}$", [5e-2])]
L = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
     r"\textbf{\CWS{} minus} & " + " & ".join(r"\cellcolor{wfsAHead}" + (r"$\sigma=$" + c if c != "All" else "All") for c, _ in cols) + r" \\",
     r"\midrule"]
for m, nm in PAIR:
    cs = []
    for c, sg in cols:
        p, lo, hi = paired("CWS", m, sg)
        cs.append(f"${sgn(p)}$ {{\\tiny[{sgn(lo)}, {sgn(hi)}]}}")
        key = {"Pilot": "PDcPilot", "MSTLS-WENDy+refine": "SelcMW", "STLSQ-EBIC": "SelcSTLSQ",
               "WeakSINDy-par": "PDcWSpar"}.get(m)
        tag = {"All": "", "$0$": "Zero", "$10^{-3}$": "Milli", "$10^{-2}$": "Centi", "$5{\\times}10^{-2}$": "Five"}[c]
        if key:
            for nmv, v in (("P", p), ("PLo", lo), ("PHi", hi)):
                macro(key + tag + nmv, (f"{v:.2f}" if v >= -0.005 else f"$-${abs(v):.2f}"), "%s")
            macro(key + tag, sgn(p), "%s")
            macro(key + tag + "Lo", sgn(lo), "%s")
            macro(key + tag + "Hi", sgn(hi), "%s")
    L.append(nm + " & " + " & ".join(cs) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_paired_core.tex"), "w").write("\n".join(L) + "\n")
p, lo, hi = paired("CWS", "Pilot", [0.0])
macro("PDcPilotZeroAbs", f"{abs(p):.2f}", "%s")
macro("PDcPilotZeroLo", sgn(lo), "%s")
macro("PDcPilotZeroHi", sgn(hi), "%s")
p, lo, hi = paired("CWS", "MSTLS+refine", None)
macro("SelcMSTLS", sgn(p), "%s")
macro("SelcMSTLSP", f"{p:.2f}", "%s")

# ------------------------------------------------------------- certificates
cw = [r for r in bench]
macro("CertNFits", len(cw), "%d")
macro("CertFinishedAll", int(all(r["cert_finished"] for r in cw)), "%d")
st = [bcoef[(r["system"], r["sigma"], r["seed"], r["eq"])]["cert_search_time"] for r in cw
      if (r["system"], r["sigma"], r["seed"], r["eq"]) in bcoef]
if st:
    macro("CertMedTime", float(np.median(st)), "%.2f")
    macro("CertMaxTime", float(np.max(st)), "%.0f")
tot = [r["cert_t"] for r in cw]
pil = [r["t_primary"] for r in cw]
macro("CWSTimeMed", float(np.median(tot)), "%.1f")
macro("CWSSpeedup", float(np.median(np.array(tot) / np.array(pil))), "%.1f")
md = [r for r in cw if "mode_finished" in r]
fin = [r for r in md if r["mode_finished"]]
macro("ModeCertN", len(fin), "%d")
macro("ModeCertTot", len(md), "%d")
macro("SamplerModePct", 100 * np.mean([r["sampler_is_mode"] for r in fin]), "%.1f")
macro("ModeMaxTimeSmall", max(r["t_bnb_mode"] for r in md if r["P"] <= 23), "%.1f")
macro("ModeUnfinSys", ", ".join(sorted(set(r["system"] for r in md if not r["mode_finished"]))), "%s")

# ------------------------------------------------------------- theorem reach
allth = thcov + [r for r in bench if r["sigma"] in (1e-3, 1e-2, 5e-2)]
clean = defaultdict(list)
for r in thclean:
    clean[r["sigma"]].append(r)
SIGT = sorted(set(r["sigma"] for r in allth))
L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
     r"$\sigma$ & \cellcolor{wfsAHead}(C1) & \cellcolor{wfsAHead}(C2) & \cellcolor{wfsAHead}Holds & "
     r"\cellcolor{wfsAHead}Sys. & \cellcolor{wfsBHead}Exact$\mid$holds & \cellcolor{wfsBHead}Noise-free design \\",
     r"\midrule"]
tot_hold, tag_of = 0, {1e-4: "A", 3e-4: "B", 1e-3: "C", 3e-3: "D", 1e-2: "E", 3e-2: "F", 5e-2: "G"}
for sg in SIGT:
    R = [r for r in allth if r["sigma"] == sg]
    ok = [r["cert_cond"]["all_ok"] for r in R]
    ex = [r["cert_exact"] for r in R if r["cert_cond"]["all_ok"]]
    c1 = np.mean([bool(r["cert_cond"].get("c1_ok")) for r in R])
    c2 = np.mean([bool(r["cert_cond"].get("c2_ok")) for r in R])
    nsys = len(set(r["system"] for r in R if r["cert_cond"]["all_ok"]))
    cl = np.mean([r["clean_ok"] for r in clean[sg]]) if clean[sg] else np.nan
    tot_hold += sum(ok)
    e = int(math.floor(math.log10(sg)))
    mant = sg / 10 ** e
    sl = f"$10^{{{e}}}$" if abs(mant - 1) < 1e-9 else f"${mant:.0f}{{\\times}}10^{{{e}}}$"
    L.append(f"{sl} & {100*c1:.0f}\\% & {100*c2:.0f}\\% & {sum(ok)} ({100*np.mean(ok):.0f}\\%) & {nsys} & "
             + (f"{100*np.mean(ex):.0f}\\%" if ex else "--") + f" & {100*cl:.0f}\\% \\\\")
    t = tag_of[sg]
    macro("ThHold" + t, 100 * np.mean(ok), "%.0f")
    macro("ThSys" + t, nsys, "%d")
    macro("ThClean" + t, 100 * cl, "%.0f")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_theorem.tex"), "w").write("\n".join(L) + "\n")
macro("ThHoldTotal", tot_hold, "%d")
assert all(r["cert_exact"] for r in allth if r["cert_cond"]["all_ok"])
rat = [r["cert_cond"]["c2_violation"]["sep"] / r["cert_cond"]["c2_violation"]["tau"]
       for r in allth if r["sigma"] == 1e-3 and r["cert_cond"].get("c2_violation")
       and r["cert_cond"]["c2_violation"].get("sep") is not None]
macro("SepRatioMed", float(np.median(rat)), "%.2f")
hr = {r["eq"]: r["theory"]["kappa_S"] for r in bench
      if r["system"] == "hindmarsh_rose" and r["sigma"] == 1e-2 and r["seed"] == 0}


def sci(v, d=0):
    if v >= 0.01:
        return f"{v:.2f}"
    e = int(math.floor(math.log10(v)))
    return f"${v / 10 ** e:.{d}f}{{\\times}}10^{{{e}}}$"


macro("HRKappaOne", sci(hr[0]), "%s")
macro("HRKappaTwo", sci(hr[1]), "%s")

# ------------------------------------------------------------- lower bound
lb = {(r["system"], r["eq"]): r for r in jl(os.path.join(RT, "competitor_lb.jsonl"))}
macro("LBInertiaThree", lb[("inertia_pendulum", 0)]["lb"]["0.001"], "%.2f")
macro("LBVarInFive", lb[("var_inertia_cubic", 0)]["lb"]["0.05"], "%.2f")
macro("LBVarMassFive", lb[("var_mass_linear", 0)]["lb"]["0.05"], "%.2f")
macro("LBPendCenti", lb[("simple_pendulum", 0)]["lb"]["0.01"], "%.2f")
macro("LBSpringDCenti", lb[("spring_mass_damper", 0)]["d1"] / 1e-2, "%.0f")
pend = [r for r in bench if r["system"] == "simple_pendulum" and r["sigma"] > 0]
macro("PendCWSExact", 100 * np.mean([r["cert_exact"] for r in pend]), "%.0f")

# ------------------------------------------------------------- nu ratio
nr = jl(os.path.join(RT, "nu_ratio.jsonl"))
if nr:
    ra = np.array([r["nu_lib"] / r["avg"] for r in nr])
    macro("NuRatioLo", float(np.quantile(ra, 0.05)), "%.1f")
    macro("NuRatioHi", float(np.quantile(ra, 0.95)), "%.0f")
    rb = np.array([r["nu_lib"] / r["ridge"] for r in nr])
    macro("NuRidgeLo", float(np.quantile(rb, 0.05)), "%.1f")
    macro("NuRidgeHi", float(np.quantile(rb, 0.95)), "%.0f")

# ------------------------------------------------------------- mechanics
mech = jl(os.path.join(RT, "mech_systems.jsonl")) + jl(os.path.join(RT, "mech_systems_coupled.jsonl"))
M = {(r["system"], r["target"]): r for r in mech}


def mrec(sys_, tgt):
    hits = [r for (s, t), r in M.items() if (s == sys_ or (s.startswith(sys_) and sys_ in
            ("planar particle", "coupled", "Lagrangian"))) and t.startswith(tgt)]
    if len(hits) != 1:
        raise KeyError((sys_, tgt, len(hits)))
    return hits[0]


def floor_at(r, s):
    return r["floor"][s - 1]


cartf = mrec("cart-pole with cart friction", "cart")
macro("MechCartFloor", sci(floor_at(cartf, 3)), "%s")
dp1 = mrec("double pendulum", "link 1")
macro("MechDPFloor", sci(floor_at(dp1, 8)), "%s")
macro("MechDPP", dp1["P"], "%d")
macro("MechPmin", min(r["P"] for r in mech), "%d")
macro("MechPmax", max(r["P"] for r in mech), "%d")
excluded = [r for r in mech if r["truth"] is None and "oracle" not in r["target"]]
f8 = [floor_at(r, 8) for r in excluded]
macro("MechCurvedMin", sci(min(f8)), "%s")
macro("MechCurvedMax", sci(max(f8)), "%s")
macro("MechCartFOneCenti", cartf["runs"]["0.01"]["f1_cert"], "%.2f")
macro("MechSCFOneCenti", mrec("spherical pendulum on a cart", "cart")["runs"]["0.01"]["f1_cert"], "%.2f")
pol = mrec("planar particle", "affine target D2[r cos ph]")
macro("MechPolarFOneMilli", pol["runs"]["0.001"]["f1_cert"], "%.2f")
macro("MechPolarFOneCenti", pol["runs"]["0.01"]["f1_cert"], "%.2f")
orc = mrec("cart-pole", "pole, oracle")
macro("MechOracleFOneZero", orc["runs"]["0.0"]["f1_cert"], "%.2f")
macro("MechOracleFOneCenti", orc["runs"]["0.01"]["f1_cert"], "%.2f")
pol2 = mrec("planar particle", "affine target D2[r sin ph]")
macro("MechPolarSinFOneCenti", pol2["runs"]["0.01"]["f1_cert"], "%.2f")
cnf = mrec("cart-pole", "cart")
macro("MechCartNFCWSCenti", cnf["runs"]["0.01"]["f1_cert"], "%.2f")
macro("MechCartNFPilotCenti", cnf["runs"]["0.01"]["f1"], "%.2f")
if any(s.startswith("coupled") for s, _ in M):
    cx = mrec("coupled", "x equation")
    cy = mrec("coupled", "y equation")
    macro("MechCoupledCenti", 0.5 * (cx["runs"]["0.01"]["f1_cert"] + cy["runs"]["0.01"]["f1_cert"]), "%.2f")
    macro("MechCoupledFive", "--", "%s")

# table of Theorem 1 predictions
ROWSF = [("Cart-pole, cart friction", "flat", 1, [("cart-pole with cart friction", "cart", r"$x$", 3),
                                                  ("cart-pole with cart friction", "pole", r"$\theta$", None)]),
         ("Cart-pole, no friction", "flat", 2, [("cart-pole", "cart", r"$x$", 2),
                                               ("cart-pole", "pole (", r"$\theta$", None),
                                               ("cart-pole", "pole, oracle", r"$w(\theta)$", 2)]),
         ("Sph.\\ pendulum on cart", "curved", 1, [("spherical pendulum on a cart", "cart", r"$x$", 3),
                                                  ("spherical pendulum on a cart", "polar", r"$\theta$", None),
                                                  ("spherical pendulum on a cart", "azimuth", r"$\varphi$", None)]),
         ("Double pendulum", "curved", 0, [("double pendulum", "link 1", r"$\theta_1$", None),
                                           ("double pendulum", "link 2", r"$\theta_2$", None)]),
         ("Particle, polar coord.", "flat", 2, [("planar particle", "natural target D2[r]", r"$r$", None),
                                                ("planar particle", "affine target D2[r cos", r"$r\cos\varphi$", 3),
                                                ("planar particle", "affine target D2[r sin", r"$r\sin\varphi$", 3)]),
         ("Metric $\\diag(1{+}y^2,1)$", "curved", 0, [("Lagrangian", "x equation", r"$x$", None),
                                                    ("Lagrangian", "y equation", r"$y$", None)]),
         ("Coupled momentum form", "flat", 2, [("coupled", "x equation", r"$x$", 4),
                                              ("coupled", "y equation", r"$y$", 3)]),
         ("Spherical pendulum", "curved", 0, [])]
L = [r"\begin{tabular}{@{}llcllc@{}}", r"\toprule",
     r"\textbf{System} & \cellcolor{wfsAHead}Metric & \cellcolor{wfsAHead}$r$ & "
     r"\cellcolor{wfsBHead}Target & \cellcolor{wfsBHead}Floor & \cellcolor{wfsBHead}F1 \\", r"\midrule"]
for name, curv, rr_, tg in ROWSF:
    if not tg:
        L.append(f"{name} & {curv} & {rr_} & -- & -- & -- \\\\")
        continue
    for i, (sy, tp, lab, s_true) in enumerate(tg):
        try:
            r = mrec(sy, tp)
        except KeyError:
            continue
        fl = floor_at(r, s_true if s_true else 8)
        fa = r["runs"]["0.001"].get("f1_cert")
        fb = r["runs"]["0.01"].get("f1_cert")
        L.append((f"{name} & {curv} & {rr_}" if i == 0 else " & & ") +
                 f" & {lab} & {sci(fl)}{'' if s_true else '$^*$'} & " +
                 (f"{fa:.2f}/{fb:.2f}" if fa is not None else "--") + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_flat.tex"), "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------- coverage
cov_new = []
seen = set()
for r in jl(os.path.join(RT, "coverage_cert_s*.jsonl")):
    k = (r["system"], r["sigma"], r["rep"], r["eq"])
    if k not in seen:
        seen.add(k)
        cov_new.append(r)
cov_old = RC.load_coverage()


def win_cov(recs, sg, level=0.9):
    """Coverage of the union over Occam's window (selected true terms of the best support)."""
    z = norm.ppf(0.5 + level / 2)
    k = n = 0
    share = []
    for r in recs:
        if r["sigma"] != sg:
            continue
        share.append(len(r["window"]) > 1)
        for j in range(len(r["truth"])):
            if not r["sel"][j]:
                continue
            n += 1
            hit = False
            for w in r["window"]:
                if w["sel"][j]:
                    est, se = w["cls"][j]
                    if se is not None and np.isfinite(se) and se > 0 and abs(est - r["truth"][j]) <= z * se:
                        hit = True
                else:
                    hit = hit or r["truth"][j] == 0
            k += hit
    return (k / n if n else np.nan), float(np.mean(share)) if share else np.nan


L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r"\textbf{Construction} & $\sigma$ & \cellcolor{wfsAHead}Pooled & \cellcolor{wfsAHead}System mean & "
     r"\cellcolor{wfsBHead}System range \\", r"\midrule"]
for sg, tag in ((1e-2, "C"), (5e-2, "E")):
    st_o = RC.coverage_stats(cov_new, "oracle_cls", sg)
    st_c = RC.coverage_stats(cov_new, "cls", sg)
    st_ce = RC.coverage_stats(cov_new, "cls_est", sg)
    st_t = RC.coverage_stats(cov_new, "tsplit", sg)
    st_p = RC.coverage_stats(cov_old, "cls", sg)
    sl = "$10^{-2}$" if tag == "C" else "$5{\\times}10^{-2}$"
    for lab, stt in (("Oracle support, CLS", st_o), ("Pilot support, CLS", st_p),
                     (r"\CWS{} support, CLS", st_c), (r"\CWS, estimated $\sigma$", st_ce),
                     (r"\CWS, temporal split", st_t)):
        L.append(f"{lab} & {sl} & {100*stt['pooled']:.0f} & {100*stt['sysw']:.0f} & "
                 f"{100*stt['smin']:.0f}--{100*stt['smax']:.0f} \\\\")
    L.append(r"\midrule" if tag == "C" else "")
    macro("CovOraclePool" + tag, 100 * st_o["pooled"], "%.0f")
    macro("CovCWSPool" + tag, 100 * st_c["pooled"], "%.0f")
    macro("CovCWSMin" + tag, 100 * st_c["smin"], "%.0f")
    macro("CovCWSMax" + tag, 100 * st_c["smax"], "%.0f")
    macro("CovCWSEst" + tag, 100 * st_ce["pooled"], "%.0f")
    macro("CovTsplit" + tag, 100 * st_t["pooled"], "%.0f")
    macro("CovPilotPool" + tag, 100 * st_p["pooled"], "%.0f")
    macro("CovPilotMin" + tag, 100 * st_p["smin"], "%.0f")
    macro("CovPilotMax" + tag, 100 * st_p["smax"], "%.0f")
    ex_c = np.mean([r["exact"] for r in cov_new if r["sigma"] == sg])
    ex_p = np.mean([r["exact"] for r in cov_old if r["sigma"] == sg])
    macro("CovExactCWS" + tag, 100 * ex_c, "%.0f")
    macro("CovExactPilot" + tag, 100 * ex_p, "%.0f")
    wc, ws = win_cov(cov_new, sg)
    macro("CovWinPool" + tag, 100 * wc, "%.0f")
    macro("CovWinShare" + tag, 100 * ws, "%.0f")
    srt = sorted(st_c["per"].items(), key=lambda kv: kv[1])
    macro("CovWorstSys" + tag, SYSNAME[srt[0][0]], "%s")
    macro("CovWorstVal" + tag, 100 * srt[0][1], "%.0f")
    macro("CovSecondSys" + tag, SYSNAME[srt[1][0]], "%s")
    macro("CovSecondVal" + tag, 100 * srt[1][1], "%.0f")
    macro("CovThirdVal" + tag, 100 * srt[2][1], "%.0f")
L = [l for l in L if l != ""]
dl = []
for sg in (1e-2, 5e-2):
    base_ = RC.coverage_stats(cov_new, "cls", sg)["pooled"]
    for k_ in ("cls_est", "tsplit"):
        dl.append(abs(RC.coverage_stats(cov_new, k_, sg)["pooled"] - base_))
macro("CovSplitDelta", 100 * max(dl), "%.0f")
macro("CovOregOracleC", 100 * RC.coverage_stats(cov_new, "oracle_cls", 1e-2)["per"]["oregonator"], "%.0f")
macro("CovHROracleC", 100 * RC.coverage_stats(cov_new, "oracle_cls", 1e-2)["per"]["hindmarsh_rose"], "%.0f")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tab_coverage_core.tex"), "w").write("\n".join(L) + "\n")
macro("CovNRec", len(cov_new), "%d")

# ------------------------------------------------------------- lab records
lab = json.load(open(os.path.join(RT, "lab_cert.json")))
pe = lab["pendulum"]
macro("LabCWSPendGap", pe["trapz"]["runnerup_gap"], "%.2f")
macro("LabCWSPendFixedTerms", len(pe["fixed"]["selected"]), "%d")
macro("LabCWSPendFixedCoef", -pe["fixed"]["selected"]["sin(x)"], "%.3f")
macro("LabCWSPendPhiFixed", pe["fixed"]["phi"], "%.0f")
macro("LabCWSPendPhiTrapz", pe["trapz"]["phi"], "%.0f")
macro("LabCWSPendPhiNogap", pe["nogap"]["phi"], "%.1f")
macro("LabCWSPendHoldS", pe["holdout"]["sindy_nrmse"], "%.2f")
macro("LabCWSPendCoef", -pe["trapz"]["selected"].get("sin(x)", float("nan")), "%.3f")
macro("LabCWSPendFirst", -pe["first_half"]["selected"].get("sin(x)", float("nan")), "%.3f")
macro("LabCWSPendSecond", -pe["second_half"]["selected"].get("sin(x)", float("nan")), "%.3f")
macro("LabCWSPendTerms", len(pe["trapz"]["selected"]), "%d")
macro("LabCWSPendHold", pe["holdout"]["wfs_nrmse"], "%.3f")
at = lab["air track"]
nm = {"x": "$x$", "x'": r"$\dot x$", "x^2 x'": r"$x^2\dot x$", "x^3": "$x^3$", "1": "$1$",
      "x^2": "$x^2$", "sin(x)": r"$\sin x$", "cos(x)": r"$\cos x$"}
macro("LabCWSOscTerms", ", ".join(nm.get(k, k) for k in at["trapz"]["selected"]), "%s")
macro("LabCWSOscHalves", "; ".join(", ".join(nm.get(k, k) for k in at[h]["selected"])
                                   for h in ("first_half", "second_half")), "%s")
macro("LabCWSOscHold", at["holdout"]["wfs_nrmse"], "%.3f")
macro("LabCWSOscHoldS", at["holdout"]["sindy_nrmse"], "%.3f")
macro("LabCWSOscPhi", at["trapz"]["phi"], "%.1f")

# ------------------------------------------------------------- teaser figure
fs.apply()
plt.rcParams["font.family"] = ["STIXGeneral", "DejaVu Serif"]   # DejaVu only for superscript 4-9
SUPT = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")
def pow10(e):
    return "1" if e == 0 else "10" + str(e).translate(SUPT)
def log_axis(axis, exps):
    axis.set_ticks([10.0 ** e for e in exps])
    axis.set_ticklabels([pow10(e) for e in exps])
    axis.set_minor_formatter(plt.NullFormatter())

# Fig. 1 (concept teaser) is drawn by code/make_fig_teaser_core.py

# ------------------------------------------------------------- write macros
with open(os.path.join(PAP, "numbers_core.tex"), "w") as f:
    f.write("% generated by code/make_core_assets.py -- do not edit\n")
    for k, v in sorted(MAC.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(MAC)} macros; tables and teaser written")


# ===================================================================== supplement and extra tables
def write(name, lines):
    open(os.path.join(TAB, name), "w").write("\n".join(lines) + "\n")


def term(nm):
    """Library term name -> LaTeX."""
    rep = {"sin(x)": r"\sin x", "cos(x)": r"\cos x", "x'": r"\dot x", "exp(-x)": r"e^{-x}",
           "sin(wt)": r"\sin\omega t", "cos(wt)": r"\cos\omega t"}
    if nm in rep:
        return "$" + rep[nm] + "$"
    if nm.startswith("D2["):
        return "$D_t^2(" + nm[3:-1].replace("^", "^") + ")$"
    return "$" + nm.replace(" ", "") + "$"


# --- lower bound table (main: nontrivial rows; supplement: all equations)
ex_eq = defaultdict(list)
for r in bench:
    ex_eq[(r["system"], r["eq"], r["sigma"])].append(r["cert_exact"])
lbrows = sorted(lb.values(), key=lambda r: (-(r["lb"] or {}).get("0.05", 0) if r["lb"] else 0))
Lm = [r"\begin{tabular}{@{}llccc|c@{}}", r"\toprule",
      r"\textbf{Equation} & \textbf{Competitor} & \multicolumn{3}{>{\columncolor{wfsAHead}}c|}{\textbf{Bound at} $\sigma=$} & "
      r"\cellcolor{wfsBHead}\CWS{} exact \\",
      r" & & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & \cellcolor{wfsBHead}at $5{\times}10^{-2}$ \\", r"\midrule"]
Ls = [r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
      r"\textbf{System} & \textbf{Eq.} & \textbf{Competitor} & $d$ at $\sigma{=}1$ & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ \\",
      r"\midrule"]
for r in sorted(lb.values(), key=lambda r: (list(SYSNAME).index(r["system"]), r["eq"])):
    comp = term(r["dropped"]) + r" $\to$ " + ", ".join(term(t) for t in r["competitor"] if t not in r["truth"])
    sname = SYSNAME[r["system"]][0].upper() + SYSNAME[r["system"]][1:]
    if r["d1"] is None:
        Ls.append(f"{sname} & {r['eq']+1} & {comp} & diverges & 0 & 0 & 0 \\\\")
        continue
    v = [r["lb"][k] for k in ("0.001", "0.01", "0.05")]
    Ls.append(f"{sname} & {r['eq']+1} & {comp} & {r['d1']:.3g} & " +
              " & ".join(f"{x:.2f}" for x in v) + r" \\")
    if max(v) >= 0.05:
        ex = np.mean(ex_eq[(r["system"], r["eq"], 0.05)])
        Lm.append(f"{sname} ({r['eq']+1}) & {comp} & " + " & ".join(f"{x:.2f}" for x in v) +
                  f" & {100*ex:.0f}\\% \\\\")
Lm += [r"\bottomrule", r"\end{tabular}"]
Ls += [r"\bottomrule", r"\end{tabular}"]
write("tab_lb.tex", Lm)
write("tab_lb_full.tex", Ls)

# --- knob sensitivity (supplement)
kn = jl(os.path.join(RT, "sweep_knobs2_s*.jsonl"))
tags = [k for k in kn[0] if k.startswith("k0=")]
L = [r"\begin{tabular}{@{}lll|ccc|c@{}}", r"\toprule",
     r"$\kappa_0$ & factor & $k$ & \multicolumn{3}{>{\columncolor{wfsAHead}}c|}{\textbf{Mean F1 at} $\sigma=$} & "
     r"\cellcolor{wfsBHead}Thm.~2 holds \\",
     r" & & & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & \cellcolor{wfsBHead}at $10^{-3}$ \\", r"\midrule"]
for tg in tags:
    k0 = float(tg.split(",")[0].split("=")[1]); mult = float(tg.split(",")[1].split("=")[1]); kk = int(tg.split(",")[2].split("=")[1])
    f = []
    for sg in (1e-3, 1e-2, 5e-2):
        R = [dict(system=r["system"], sigma=sg, seed=r["seed"], f1=r[tg]["f1"]) for r in kn if r["sigma"] == sg]
        f.append(sysw(R))
    hold = np.mean([r[tg]["ok"] for r in kn if r["sigma"] == 1e-3])
    sel_ = (k0 == 1e-3 and mult == 2.0 and kk == 8)
    pre = r"\rowcolor{wfsOurs}" if sel_ else ""
    e0 = int(round(math.log10(k0)))
    L.append(pre + f"$10^{{{e0}}}$ & {mult:g} & {kk} & " + " & ".join(f"{x:.3f}" for x in f) + f" & {100*hold:.0f}\\% \\\\")
pil = [sysw([dict(system=r["system"], sigma=sg, seed=r["seed"], f1=r["f1_primary"]) for r in kn if r["sigma"] == sg])
       for sg in (1e-3, 1e-2, 5e-2)]
L.append(r"\midrule")
L.append(r"\multicolumn{3}{@{}l|}{Pilot} & " + " & ".join(f"{x:.3f}" for x in pil) + r" & -- \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_knobs.tex", L)
macro("KnobSeeds", 2, "%d")
KN = {}
for tg in tags:
    k0 = float(tg.split(",")[0].split("=")[1]); mult = float(tg.split(",")[1].split("=")[1]); kk = int(tg.split(",")[2].split("=")[1])
    if mult == 2.0 and kk == 8:
        f_all = np.mean([sysw([dict(system=r["system"], sigma=sg, seed=r["seed"], f1=r[tg]["f1"]) for r in kn if r["sigma"] == sg])
                         for sg in (1e-3, 1e-2, 5e-2)])
        KN[k0] = (f_all, 100 * np.mean([r[tg]["ok"] for r in kn if r["sigma"] == 1e-3]))
macro("KnobHoldLo", KN[1e-3][1], "%.0f")
macro("KnobHoldHi", KN[1e-2][1], "%.0f")
macro("KnobFOneDrop", KN[1e-3][0] - KN[1e-2][0], "%.2f")

# --- per-system F1, pilot and CWS (supplement)
L = [r"\begin{tabular}{@{}l|cc|cc|cc|cc@{}}", r"\toprule",
     r"\textbf{System} & \multicolumn{2}{c|}{$\sigma=0$} & \multicolumn{2}{c|}{$10^{-3}$} & "
     r"\multicolumn{2}{c|}{$10^{-2}$} & \multicolumn{2}{c}{$5{\times}10^{-2}$} \\",
     r" & Pil. & \cellcolor{wfsOurs}\CWS & Pil. & \cellcolor{wfsOurs}\CWS & Pil. & \cellcolor{wfsOurs}\CWS & Pil. & \cellcolor{wfsOurs}\CWS \\",
     r"\midrule"]
for s in SYSNAME:
    cs = []
    for sg in SIG:
        R = [r for r in bench if r["system"] == s and r["sigma"] == sg]
        a, b = np.mean([r["f1_primary"] for r in R]), np.mean([r["cert_f1"] for r in R])
        cs += [f"{a:.2f}", bold(f"{b:.2f}", b > a + 1e-9)]
    L.append(SYSNAME[s][0].upper() + SYSNAME[s][1:] + " & " + " & ".join(cs) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_persys_cws.tex", L)

# --- mechanical systems, full (supplement)
MSYS = {"cart-pole with cart friction": "Cart-pole, friction", "cart-pole": "Cart-pole, no friction",
        "spherical pendulum on a cart": "Sph.\\ pendulum on cart", "double pendulum": "Double pendulum",
        "planar particle in polar coordinates": "Particle, polar coord.",
        "Lagrangian, metric diag(1 + y^2, 1)": "Metric $\\diag(1{+}y^2,1)$",
        "coupled momentum form": "Coupled momentum form"}
MTGT = {"cart (D2[x])": "$x$", "pole (D2[th])": "$\\theta$", "pole, oracle atom (D2[w(th)])": "$w(\\theta)$",
        "polar angle (D2[th])": "$\\theta$", "azimuth (D2[ph])": "$\\varphi$",
        "link 1 (D2[th1])": "$\\theta_1$", "link 2 (D2[th2])": "$\\theta_2$",
        "natural target D2[r]": "$r$", "natural target D2[ph]": "$\\varphi$",
        "affine target D2[r cos ph]": "$r\\cos\\varphi$", "affine target D2[r sin ph]": "$r\\sin\\varphi$",
        "x equation (D2[x])": "$x$", "y equation (D2[y])": "$y$"}
L = [r"\begin{tabular}{@{}llc|ccc|ccc@{}}", r"\toprule",
     r"\textbf{System} & \textbf{Target} & $P$ & \multicolumn{3}{c|}{Floor at $s=$} & \multicolumn{3}{c}{F1 pilot / \CWS{} at $\sigma=$} \\",
     r" & & & 2 & 4 & 8 & 0 & $10^{-3}$ & $10^{-2}$ \\", r"\midrule"]
prev = None
for r in mech:
    runs = r["runs"]
    if r["truth"]:
        fcol = " & ".join(f"{runs[k]['f1']:.2f}/{runs[k]['f1_cert']:.2f}" for k in ("0.0", "0.001", "0.01"))
    else:
        fcol = r"\multicolumn{3}{c}{no sparse relation}"
    nm_ = MSYS[r["system"]] if r["system"] != prev else ""
    prev = r["system"]
    L.append(nm_ + " & " + MTGT[r["target"]] + f" & {r['P']} & " +
             " & ".join(sci(r["floor"][i]) for i in (1, 3, 7)) + " & " + fcol + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_mech_full.tex", L)

# --- laboratory records (supplement)
L = [r"\begin{tabular}{@{}llp{3.1cm}cc@{}}", r"\toprule",
     r"\textbf{Record} & \textbf{Fit} & \textbf{Selected terms (coefficient)} & $\hat\phi$ & gap \\", r"\midrule"]
for rec_, lab_ in (("pendulum", "Pendulum"), ("air track", "Air track")):
    for mode, ml in (("fixed", "fixed step"), ("trapz", "trapezoid"), ("nogap", "gaps removed"),
                     ("first_half", "first half"), ("second_half", "second half")):
        d = lab[rec_][mode]
        tt = ", ".join(f"{term(k)} ({v:.3g})" for k, v in d["selected"].items())
        L.append((lab_ if mode == "fixed" else "") + f" & {ml} & {tt} & {d['phi']:.3g} & {d['runnerup_gap']:.2f} \\\\")
    h = lab[rec_]["holdout"]
    L.append(f" & hold-out NRMSE & \\CWS{{}} {h['wfs_nrmse']:.3f}, SINDy {h['sindy_nrmse']:.3f} & & \\\\")
    L.append(r"\midrule" if rec_ == "pendulum" else "")
L = [l for l in L if l != ""] + [r"\bottomrule", r"\end{tabular}"]
write("tab_lab_cws.tex", L)

# --- coverage by system (supplement)
L = [r"\begin{tabular}{@{}l|ccc|ccc@{}}", r"\toprule",
     r"\textbf{System} & \multicolumn{3}{c|}{$\sigma=10^{-2}$} & \multicolumn{3}{c}{$\sigma=5{\times}10^{-2}$} \\",
     r" & Oracle & Pilot & \cellcolor{wfsOurs}\CWS & Oracle & Pilot & \cellcolor{wfsOurs}\CWS \\", r"\midrule"]
per = {}
for sg in (1e-2, 5e-2):
    per[sg] = (RC.coverage_stats(cov_new, "oracle_cls", sg)["per"], RC.coverage_stats(cov_old, "cls", sg)["per"],
               RC.coverage_stats(cov_new, "cls", sg)["per"])
for s in SYSNAME:
    cs = []
    for sg in (1e-2, 5e-2):
        cs += [f"{100*per[sg][i].get(s, np.nan):.0f}" if s in per[sg][i] else "--" for i in range(3)]
    L.append(SYSNAME[s][0].upper() + SYSNAME[s][1:] + " & " + " & ".join(cs) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_cov_sys.tex", L)

# --- ablation inside CWS (main)
ab = dedupe(jl(os.path.join(RT, "ablate_cws_s*.jsonl")), keys=("system", "sigma", "seed", "eq"))
if ab:
    VAR = [("cws", r"\CWS{} (exact search, $\hat\nu$, $2\rho_{\mathrm{req}}$, $\kappa_0$)"),
           ("nu_avg", r"noise scale: row-average variance"),
           ("nu_ridge", r"noise scale: sampler's ridge variance"),
           ("pen_bic", r"penalty: BIC, $\tfrac12\log M$"),
           ("pen_ebic", r"penalty: EBIC, $\tfrac12(\log M{+}2\log P)$"),
           ("greedy", r"search: greedy forward"),
           ("nokappa", r"no conditioning constraint ($\kappa_0{=}0$)"),
           ("sig_true", r"true noise level in $\hat C$")]
    abr = []
    for r in ab:
        for v, _ in VAR:
            abr.append(dict(system=r["system"], group=r["group"], sigma=r["sigma"], seed=r["seed"],
                            eq=r["eq"], method="ab_" + v, f1=r[v]["f1"]))
        abr.append(dict(system=r["system"], group=r["group"], sigma=r["sigma"], seed=r["seed"],
                        eq=r["eq"], method="ab_pilot", f1=r["f1_pilot"]))
    def ab_pair(a_, b_, sg=None):
        ra = [r for r in abr if r["method"] == a_ and (sg is None or r["sigma"] in sg)]
        rb = [r for r in abr if r["method"] == b_ and (sg is None or r["sigma"] in sg)]
        pa, pb = per_sss(ra), per_sss(rb)
        return cluster_ci({s_: np.array([pa[s_][d] - pb[s_][d] for d in sorted(pa[s_])]) for s_ in pa})
    L = [r"\begin{tabular}{@{}lccccc|c@{}}", r"\toprule",
         r"\textbf{Variant} & \multicolumn{4}{>{\columncolor{wfsAHead}}c}{\textbf{Mean F1 at} $\sigma=$} & "
         r"\cellcolor{wfsAHead}All & \cellcolor{wfsBHead}\CWS{} minus variant \\",
         r" & 0 & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & & \cellcolor{wfsBHead}(95\% interval) \\", r"\midrule"]
    for v, lab_ in VAR + [("pilot", "pilot (sampler, no exact search)")]:
        rr = [r for r in abr if r["method"] == "ab_" + v]
        vals = [sysw([r for r in rr if r["sigma"] == sg]) for sg in SIG] + [sysw(rr)]
        if v == "cws":
            dcol = "--"
        else:
            p_, lo_, hi_ = ab_pair("ab_cws", "ab_" + v)
            dcol = f"${sgn(p_)}$ {{\\tiny[{sgn(lo_)}, {sgn(hi_)}]}}"
            macro("Ab" + v.replace("_", "").title() + "D", f"{p_:.2f}" if p_ >= -0.005 else f"$-${abs(p_):.2f}", "%s")
            macro("Ab" + v.replace("_", "").title() + "DLo", sgn(lo_), "%s")
            macro("Ab" + v.replace("_", "").title() + "DHi", sgn(hi_), "%s")
            p5, lo5, hi5 = ab_pair("ab_cws", "ab_" + v, [5e-2])
            macro("Ab" + v.replace("_", "").title() + "DFive", f"{p5:.2f}" if p5 >= -0.005 else f"$-${abs(p5):.2f}", "%s")
        pre = r"\rowcolor{wfsOurs}" if v == "cws" else ""
        L.append(pre + lab_ + " & " + " & ".join(f"{x:.3f}" for x in vals) + " & " + dcol + r" \\")
        macro("Ab" + v.replace("_", "").title() + "All", vals[-1], "%.3f")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ablate_cws.tex", L)
    macro("AbNFits", len(ab), "%d")
    hr_nk = float(np.mean([r["nokappa"]["f1"] for r in ab if r["system"] == "hindmarsh_rose"]))
    hr_cw = float(np.mean([r["cws"]["f1"] for r in ab if r["system"] == "hindmarsh_rose"]))
    macro("HRNoKappa", hr_nk, "%.2f")
    macro("HRCWS", hr_cw, "%.2f")
    hr_best_other = max(sysw([r for r in rows if r["method"] == m and r["system"] == "hindmarsh_rose"])
                        for m in methods)
    macro("HRBestOther", hr_best_other, "%.2f")
    assert hr_nk > hr_best_other, (hr_nk, hr_best_other)   # text claims "highest of all methods"
    macro("AbGreedyFin", 0, "%d")
    macro("AbNokappaUnfin", sum(1 for r in ab if not r["nokappa"]["finished"]), "%d")

# --- denser truth and missing term (supplement; summary macros)
dt = [json.loads(l) for l in open(os.path.join(RT, "denser_truth.jsonl"))]
den = [r for r in dt if r["kind"] == "denser"]
mis = [r for r in dt if r["kind"] == "missing"]
L = [r"\begin{tabular}{@{}llccc|c@{}}", r"\toprule",
     r"\textbf{Equation} & \textbf{True (denser) model} & \multicolumn{3}{>{\columncolor{wfsAHead}}c|}{\CWS{} F1 at $\sigma=$} & "
     r"\cellcolor{wfsBHead}Sparser model \\",
     r" & & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & \cellcolor{wfsBHead}selected \\", r"\midrule"]
for k in sorted(set((r["system"], r["eq"]) for r in den), key=lambda k: list(SYSNAME).index(k[0])):
    X = [r for r in den if (r["system"], r["eq"]) == k]
    f = [np.mean([r["f1_cws"] for r in X if r["sigma"] == sg]) for sg in (1e-3, 1e-2, 5e-2)]
    sp = np.mean([r["cws_is_sparse_model"] for r in X])
    tr = ", ".join(term(t_) for t_ in X[0]["truth"])
    nm_ = SYSNAME[k[0]][0].upper() + SYSNAME[k[0]][1:]
    L.append(f"{nm_} ({k[1]+1}) & {tr} & " + " & ".join(f"{x:.2f}" for x in f) + f" & {100*sp:.0f}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_denser.tex", L)
macro("DenNEq", len(set((r["system"], r["eq"]) for r in den)), "%d")
macro("DenFOneCWS", float(np.mean([r["f1_cws"] for r in den])), "%.2f")
macro("DenFOnePilot", float(np.mean([r["f1_pilot"] for r in den])), "%.2f")
macro("DenSparsePct", 100 * float(np.mean([r["cws_is_sparse_model"] for r in den])), "%.0f")
macro("DenPendSparsePct", 100 * float(np.mean([r["cws_is_sparse_model"] for r in den if r["system"] == "simple_pendulum"])), "%.0f")
macro("MisKeptPct", 100 * float(np.mean([r["kept_remaining"] for r in mis])), "%.0f")
macro("MisSubPct", 100 * float(np.mean([len(r["substitutes"]) > 0 for r in mis])), "%.0f")

# --- real records (main)
M_ROWS_FULL = "all"
rm = json.load(open(os.path.join(RT, "real_mech.json")))
EL = {"th1": {"sin th1", "cos(th1-th2) th2''", "sin(th1-th2) th2'^2"},
      "th2": {"sin th2", "cos(th1-th2) th1''", "sin(th1-th2) th1'^2"}}
L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
     r"\textbf{Record} & \textbf{Target} & Windows & \cellcolor{wfsAHead}$\mathcal D$, $s{=}3$ & "
     r"\cellcolor{wfsAHead}$\mathcal D$, $s{=}8$ & \cellcolor{wfsBHead}$+$velocity, $s{=}3$ \\", r"\midrule"]
for tr_, lab_ in (("double_pendulum_trial0", "Double pendulum, run 1"), ("double_pendulum_trial1", "Double pendulum, run 2")):
    for i, tg in enumerate(("th1", "th2")):
        D = rm[tr_]["res"][f"{tg}|D"]
        V = rm[tr_]["res"][f"{tg}|D+velocity"]
        el = "" if set(V["support3"]) == EL[tg] else "$^\\dagger$"
        L.append((lab_ if i == 0 else "") + f" & $\\theta_{tg[-1]}$ & {D['rows']} & {D['floor'][2]:.3f} & "
                 f"{D['floor'][7]:.3f} & {V['floor'][2]:.3f}{el} \\\\")
        tag = ("A" if tr_.endswith("0") else "B") + ("One" if tg == "th1" else "Two")
        macro("RDp" + tag + "D", D["floor"][2], "%.3f")
        macro("RDp" + tag + "DEight", D["floor"][7], "%.3f")
        macro("RDp" + tag + "V", V["floor"][2], "%.3f")
        macro("RDp" + tag + "Rows", D["rows"], "%d")
        macro("RDp" + tag + "EL", int(set(V["support3"]) == EL[tg]), "%d")
L.append(r"\midrule")
cc = rm["coupled_carts"]["res"]
for i, tg in enumerate(("x1", "x2")):
    L.append(("Coupled carts" if i == 0 else "") + f" & $x_{tg[-1]}$ & {M_ROWS_FULL} & \\multicolumn{{3}}{{l}}{{$s{{=}}2$: {cc[tg]['floor'][1]:.3f}, terms $x_1,x_2$}} \\\\")
    macro("RCart" + ("One" if tg == "x1" else "Two"), cc[tg]["floor"][1], "%.3f")
sp_ = rm["single_pendulum"]["res"]["x"]
L.append(f"Pendulum & $x$ & {M_ROWS_FULL} & \\multicolumn{{3}}{{l}}{{$s{{=}}1$: {sp_['floor'][0]:.3f}, term $\\sin x$}} \\\\")
macro("RPendOne", sp_["floor"][0], "%.3f")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_real.tex", L)
for i in (0, 1):
    for tg in ("th1", "th2"):
        r_ = rm[f"double_pendulum_trial{i}_narrow"]["res"]
        macro(f"RNarrow{'AB'[i]}{'One' if tg=='th1' else 'Two'}Ratio",
              r_[f"{tg}|D"]["floor"][2] / r_[f"{tg}|D+velocity"]["floor"][2], "%.1f")

# --- blind target search (main table + macros)
ts_ = json.load(open(os.path.join(RT, "target_search.json")))
tsn = json.load(open(os.path.join(RT, "target_search_null.json")))


def ts_term(nm):
    g = nm[3:-1]
    rep = {"x^0 y^1": "y", "x^0 y^3": "y^3", "x^1 y^2": "xy^2", "x^2 y^0": "x^2", "x y": "xy",
           "sin th cos ph": r"\sin\theta\cos\varphi", "r cos ph": r"r\cos\varphi",
           "r sin ph": r"r\sin\varphi", "r^3 sin ph": r"r^3\sin\varphi", "r^3 cos ph": r"r^3\cos\varphi",
           "sin th": r"\sin\theta", "cos th": r"\cos\theta", "th": r"\theta", "ph": r"\varphi",
           "cos ph": r"\cos\varphi", "sin ph": r"\sin\varphi", "th^2/2": r"\theta^2/2"}
    return "$" + rep.get(g, g) + "$"


TS_ROWS = [("cart-pole, friction", "Cart-pole, cart friction"),
           ("cart-pole, no friction", "Cart-pole, no friction"),
           ("spherical pendulum on a cart", "Spherical pendulum on cart"),
           ("double pendulum", "Double pendulum"),
           ("metric diag(1+y^2,1)", r"Metric $\diag(1{+}y^2,1)$"),
           ("particle, polar coordinates", "Particle, polar coordinates"),
           ("coupled momentum form", "Coupled momentum form")]
SIG_TS = ("0.001", "0.003", "0.01")
L = [r"\begin{tabular}{@{}lcc|ccc|l@{}}", r"\toprule",
     r"\textbf{System} & $r$ & $r_{\mathcal D}$ & \multicolumn{3}{>{\columncolor{wfsAHead}}c|}{\textbf{Runs with} $\hat r=r_{\mathcal D}$ \textbf{at} $\sigma=$} & "
     r"\cellcolor{wfsBHead}\textbf{Accepted at} $10^{-3}$ \\",
     r" & & & $10^{-3}$ & $3{\times}10^{-3}$ & $10^{-2}$ & \cellcolor{wfsBHead} \\", r"\midrule"]
agree = {s: [0, 0] for s in SIG_TS}
for key, lab_ in TS_ROWS:
    rec = ts_[key]
    rd = rec["expect"]["inlib"]
    cells_ = []
    for s in SIG_TS:
        runs = rec["runs"][s]
        k_ = sum(int(x["rank"] == rd) for x in runs)
        agree[s][0] += k_
        agree[s][1] += len(runs)
        cells_.append(f"{k_}/{len(runs)}")
    runs = rec["runs"]["0.001"]
    cnt = defaultdict(int)
    for x in runs:
        for nm, v in x["cands"].items():
            cnt[nm] += int(v["accept"])
    acc_ = [nm for nm, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if c >= len(runs) / 2]
    L.append(f"{lab_} & {rec['expect']['r']} & {rd} & " + " & ".join(cells_) + " & "
             + (", ".join(ts_term(n) for n in acc_) if acc_ else "none") + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_tsearch.tex", L)
for s, tag in zip(SIG_TS, ("A", "B", "C")):
    macro("TSAgree" + tag, agree[s][0], "%d")
    macro("TSRuns" + tag, agree[s][1], "%d")
    macro("TSAgreePct" + tag, 100 * agree[s][0] / agree[s][1], "%.0f")
macro("TSNSeeds", len(ts_["double pendulum"]["runs"]["0.001"]), "%d")
TS_TRUE = {"cart-pole, friction": {"D2[x]", "D2[sin th]"}, "cart-pole, no friction": {"D2[x]", "D2[sin th]"},
           "spherical pendulum on a cart": {"D2[x]", "D2[sin th cos ph]"}, "double pendulum": set(),
           "particle, polar coordinates": {"D2[r cos ph]", "D2[r sin ph]"}, "metric diag(1+y^2,1)": set(),
           "coupled momentum form": {"D2[x]", "D2[y]", "D2[x y]", "D2[x^2/2]"}}


def ts_rates(res, s):
    tr, fa = [0, 0], [0, 0]
    for n_, r_ in res.items():
        for x in r_["runs"][s]:
            for k_, v_ in x["cands"].items():
                cell_ = tr if k_ in TS_TRUE[n_] else fa
                cell_[0] += int(v_["accept"])
                cell_[1] += 1
    return tr, fa


for s, tag in zip(SIG_TS, ("A", "B", "C")):
    tr, fa = ts_rates(ts_, s)
    macro("TSTrueAcc" + tag, 100 * tr[0] / tr[1], "%.0f")
    macro("TSFalseAcc" + tag, 100 * fa[0] / fa[1], "%.1f")
    macro("TSFalseAccN" + tag, fa[0], "%d")
macro("TSFalseN", ts_rates(ts_, "0.001")[1][1], "%d")
macro("TSTrueN", ts_rates(ts_, "0.001")[0][1], "%d")
# misses at 1e-3 apart from the frictionless cart's sin(theta) target (design-noise attenuation)
_m = [0, 0]
for n_, r_ in ts_.items():
    for x in r_["runs"]["0.001"]:
        for k_, v_ in x["cands"].items():
            if k_ in TS_TRUE[n_] and not (n_ == "cart-pole, no friction" and k_ == "D2[sin th]"):
                _m[0] += int(not v_["accept"]); _m[1] += 1
macro("TSOtherMissPct", 100 * _m[0] / _m[1], "%.1f")
_nf = ts_["cart-pole, no friction"]["runs"]["0.001"]
macro("TSNFSinRej", sum(int(not x["cands"]["D2[sin th]"]["accept"]) for x in _nf), "%d")
# distractor variant (merged shards) and measured records
import glob as _glob
_dist = {}
for f_ in sorted(_glob.glob(os.path.join(RT, "target_search_distract_s*.json"))):
    _dist.update(json.load(open(f_)))
if len(_dist) == len(TS_TRUE):
    for s, tag in zip(SIG_TS, ("A", "B", "C")):
        tr, fa = ts_rates(_dist, s)
        macro("TDTrueAcc" + tag, 100 * tr[0] / tr[1], "%.0f")
        macro("TDFalseAcc" + tag, 100 * fa[0] / fa[1], "%.1f")
        macro("TDFalseAccN" + tag, fa[0], "%d")
        macro("TDAgree" + tag, sum(int(x["rank"] == _dist[n_]["expect"]["inlib"]) for n_ in _dist for x in _dist[n_]["runs"][s]), "%d")
    macro("TDFalseN", ts_rates(_dist, "0.001")[1][1], "%d")
    _nd = [sum(1 for k_ in r_["candidates"] if "~" in k_) for r_ in _dist.values()]
    macro("TDNDistractLo", min(_nd), "%d")
    macro("TDNDistractHi", max(_nd), "%d")
_rt = json.load(open(os.path.join(RT, "real_tsearch.json")))
_cc = _rt["coupled carts"]["cands"]
macro("RTCartTrueMax", max(v["ratio"] for k, v in _cc.items() if v["in_true"]), "%.1f")
macro("RTCartTrueMin", min(v["ratio"] for k, v in _cc.items() if v["in_true"]), "%.1f")
macro("RTCartOtherMin", min(v["ratio"] for k, v in _cc.items() if not v["in_true"]), "%.0f")
macro("RTDPMin", min(v["ratio"] for v in _rt["double pendulum (run 1)"]["cands"].values()), "%.0f")
_pc = _rt["pendulum"]["cands"]
macro("RTPendTrue", _pc["D2[x]"]["ratio"], "%.0f")
macro("RTPendOtherMin", min(v["ratio"] for k, v in _pc.items() if k != "D2[x]"), "%.0f")
macro("RTAccepted", sum(int(v["accept"]) for r in _rt.values() for v in r["cands"].values()), "%d")
macro("TSNullRej", 100 * tsn["0.001"]["reject_001"], "%.1f")
macro("TSNullRejC", 100 * tsn["0.01"]["reject_001"], "%.1f")
macro("TSNullMed", tsn["0.001"]["ratio_median"], "%.2f")
macro("TSNullQ", tsn["0.001"]["ratio_q95"], "%.2f")
macro("TSNullN", tsn["0.001"]["n"], "%d")
dp_ = ts_["double pendulum"]["runs"]
macro("TSDPMinRatio", min(v["ratio"] for s in SIG_TS for x in dp_[s] for v in x["cands"].values()), "%.0f")
assert all(x["rank"] == 0 for s in SIG_TS for x in dp_[s]), "double pendulum must accept nothing"
macro("TSDPRuns", sum(len(dp_[s]) for s in SIG_TS), "%d")
macro("TSDiagAccC", sum(int(x["cands"]["D2[x^0 y^1]"]["accept"]) for x in ts_["metric diag(1+y^2,1)"]["runs"]["0.01"]), "%d")
macro("TSDiagFloor", sci(ts_["metric diag(1+y^2,1)"]["floor0"]["D2[x^0 y^1]"]), "%s")
_nf = [v for k, v in ts_["cart-pole, friction"]["floor0"].items() if k in ("D2[th]", "D2[cos th]", "D2[th^2/2]")]
macro("TSNearLo", sci(min(_nf)), "%s")
macro("TSNearHi", sci(max(_nf)), "%s")

# --- Silverbox benchmark (main table + macros)
sb = json.load(open(os.path.join(RT, "silverbox.json")))
sbn_ = json.load(open(os.path.join(RT, "silverbox_nu.json")))["after pruning"]
sbt = json.load(open(os.path.join(RT, "silverbox_tuned.json")))
SBM = dict(sb["models"])
SBM["CWS, residual noise scale"] = dict(sbn_, n_terms=sbn_["n_terms"])
for k_, v_ in sbt.items():
    SBM[k_] = dict(v_, n_terms=len(v_["terms"]))
SB_ORDER = [("CWS", r"\textbf{\CWS{} (ours)}"),
            ("CWS, residual noise scale", r"\CWS, $\hat\nu$ from residual"),
            ("pilot", "Pilot"),
            ("MSTLS (WSINDy)", "MSTLS, WSINDy loss"), ("MSTLS, threshold tuned", "MSTLS, tuned threshold"),
            ("SINDy (strong form)", "SINDy, EBIC threshold"), ("SINDy, threshold tuned", "SINDy, tuned threshold"),
            ("linear second order", "Linear, second order")]
SB_SPL = ("test_ms", "arrow_noex", "arrow")
best_sb = {sp_: min(SBM[m][sp_] for m, _ in SB_ORDER) for sp_ in SB_SPL}
L = [r"\begin{tabular}{@{}lc|ccc@{}}", r"\toprule",
     r"\textbf{Model} & Terms & \multicolumn{3}{>{\columncolor{wfsAHead}}c@{}}{\textbf{Simulation RMSE (mV)}} \\",
     r" & & Multisine & Arrow, interp. & Arrow, full \\", r"\midrule"]
for m, lab_ in SB_ORDER:
    rec = SBM[m]
    pre = r"\rowcolor{wfsOurs}" if m.startswith("CWS") else ""
    cs = []
    for sp_ in SB_SPL:
        v = rec[sp_]
        cs.append("--" if not np.isfinite(v) else bold(f"{v:.2f}", abs(v - best_sb[sp_]) < 1e-12))
    L.append(pre + f"{lab_} & {rec['n_terms']} & " + " & ".join(cs) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_silverbox.tex", L)
for m, tag in (("MSTLS, threshold tuned", "MSTLSTuned"), ("SINDy, threshold tuned", "SindyTuned")):
    for sp_, st_ in zip(SB_SPL, ("Ms", "Noex", "Arrow")):
        macro("SB" + tag + st_, SBM[m][sp_], "%.2f")
    macro("SB" + tag + "Terms", SBM[m]["n_terms"], "%d")
assert sbt["MSTLS, threshold tuned"]["terms"] == sbn_["terms"], "tuned MSTLS and CWS(nu_res) supports differ"
macro("SBTunedSame", 1, "%d")
SBN = {"CWS": "CWS", "pilot": "Pilot", "least squares, all terms": "LS", "MSTLS (WSINDy)": "MSTLS",
       "SINDy (strong form)": "Sindy", "linear second order": "Lin"}
for m, tag in SBN.items():
    for sp_, st_ in zip(SB_SPL, ("Ms", "Noex", "Arrow")):
        v = sb["models"][m][sp_]
        macro("SB" + tag + st_, v if np.isfinite(v) else float("nan"), "%.2f")
    macro("SB" + tag + "Terms", sb["models"][m]["n_terms"], "%d")
macro("SBYrms", sb["y_rms_mv"], "%.0f")
macro("SBPct", 100 * sb["models"]["CWS"]["arrow"] / sb["y_rms_mv"], "%.0f")
_w = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
macro("SBPctTxt", _w[int(round(100 * sb["models"]["CWS"]["arrow"] / sb["y_rms_mv"]))], "%s")
macro("SBSindyWin", sb["choice"]["SINDy (strong form)"], "%d")
macro("SBNTrain", sb["n_train"], "%d")
SBT = {"D1[y]": r"\dot y", "1": "1", "y": "y", "y^2": "y^2", "y^3": "y^3", "u": "u",
       "D1[y^2/2]": r"y\dot y", "D1[y^3/3]": r"y^2\dot y", "y^4": "y^4", "y^5": "y^5", "D1[u]": r"\dot u"}
macro("SBCWSTermList", "$" + ",".join(SBT[k] for k in sb["models"]["CWS"]["terms"]) + "$", "%s")
assert SBM["CWS"]["arrow"] <= min(SBM[m]["arrow"] for m, _ in SB_ORDER) + 1e-12
sbn = json.load(open(os.path.join(RT, "silverbox_nu.json")))
macro("SBNuTerms", sbn["after pruning"]["n_terms"], "%d")
macro("SBNuArrow", sbn["after pruning"]["arrow"], "%.2f")
macro("SBNuMs", sbn["after pruning"]["test_ms"], "%.2f")
macro("SBNuExtra", ", ".join("$" + SBT[k] + "$" for k in sbn["after pruning"]["terms"]
                            if k not in sb["models"]["CWS"]["terms"]), "%s")
macro("SBSigmaHat", 1e3 * sb["cws_info"]["sigma_hat"], "%.1f")
macro("SBWidthCWS", "$\\{" + ",".join(str(x) for x in sb["choice"]["CWS"]) + "\\}$", "%s")
macro("SBWidthMSTLS", "$\\{" + ",".join(str(x) for x in sb["choice"]["MSTLS (WSINDy)"]) + "\\}$", "%s")
macro("SBMSTLSNarrow", min(v for k, v in sb["validation"]["MSTLS (WSINDy)"].items()
                           if k != str(tuple(sb["choice"]["MSTLS (WSINDy)"]))), "%.0f")
macro("TSNullQC", tsn["0.01"]["ratio_q95"], "%.2f")
macro("SBNuRatio", sb["cws_info"]["nu_noise"] / sb["cws_info"]["nu_res"], "%.0f")
_f2 = json.load(open(os.path.join(RT, "fig2_silverbox.json")))["coef"]
def _tex(v):
    e = int(np.floor(np.log10(abs(v))))
    return f"{abs(v):.1f}" if e < 3 else f"{abs(v) / 10 ** e:.2f}{{\\times}}10^{{{e}}}"
_terms = [("D1[y]", r"\dot y"), ("1", ""), ("y", "y"), ("y^2", "y^2"), ("y^3", "y^3")]
_rhs = "".join((" + " if -_f2[k] > 0 else " - ") + _tex(-_f2[k]) + t for k, t in _terms if k in _f2)
macro("SBEquation", "$\\ddot y" + _rhs + " = " + _tex(_f2["u"]) + "\\,u$", "%s")

# --- lab records: weak-form baseline (MSTLS) forecast
macro("LabMSTLSPendHold", lab["pendulum"]["holdout"]["mstls_nrmse"], "%.2f")
macro("LabMSTLSPendTerms", ", ".join(term(k) for k in lab["pendulum"]["holdout"]["mstls_selected"]), "%s")
macro("LabMSTLSOscHold", lab["air track"]["holdout"]["mstls_nrmse"], "%.3f")

# --- Fig. 3: results figure (ablation, paired differences, reach of Theorem 2, blind search)
fig, axs = plt.subplots(1, 4, figsize=(fs.TEXT_W, 1.68),
                        gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.0, 1.45], wspace=0.55))
# (a) ablation forest plot: CWS minus variant, all 740 fits
ax = axs[0]
AV = [("greedy", "greedy search"), ("nu_avg", r"row-average $\hat\nu$"), ("nu_ridge", r"ridge $\hat\nu$"),
      ("pen_bic", "BIC penalty"), ("pen_ebic", "EBIC penalty"), ("sig_true", r"true $\sigma$ in $\hat C$"),
      ("nokappa", "no \u03ba constraint"), ("pilot", "pilot only")]
for i, (v, lab_) in enumerate(AV):
    p_, lo_, hi_ = ab_pair("ab_cws", "ab_" + v)
    col = fs.OURS if lo_ > 0 else (fs.RED if hi_ < 0 else "#555555")
    ax.plot([lo_, hi_], [i, i], color=col, lw=1.0)
    ax.plot([p_], [i], marker="o", ms=2.8, color=col)
ax.axvline(0, color="black", lw=0.5)
ax.set_yticks(range(len(AV)))
ax.set_yticklabels([l for _, l in AV])
ax.set_ylim(len(AV) - 0.5, -0.5)
ax.set_xlabel(r"$\Delta$F1, CWS minus variant")
ax.grid(True, axis="x")
# (b) paired differences against noise
ax = axs[1]
SIGP = [0.0, 1e-3, 1e-2, 5e-2]
PP = [("Pilot", "pilot", fs.OURS), ("WeakSINDy-par", "WSINDy-par", fs.BLUE),
      ("MSTLS-WENDy+refine", "MSTLS--WENDy", fs.ORANGE), ("STLSQ-EBIC", "STLSQ--EBIC", "#7a4fa3")]
for j, (m_, lab_, col) in enumerate(PP):
    pts = [paired("CWS", m_, [sg]) for sg in SIGP]
    xs = np.arange(len(SIGP)) + (j - 1.5) * 0.09
    ax.errorbar(xs, [q[0] for q in pts], yerr=[[q[0] - q[1] for q in pts], [q[2] - q[0] for q in pts]],
                color=col, lw=0.8, marker="o", ms=2.4, capsize=1.2, elinewidth=0.6, label=lab_.replace("--", "-"))
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(range(len(SIGP)))
ax.set_xticklabels(["0", "10\u207b\u00b3", "10\u207b\u00b2", "5\u00d710\u207b\u00b2"])
ax.set_xlabel(r"noise $\sigma$")
ax.set_ylabel(r"$\Delta$F1, CWS minus method")
ax.set_ylim(-0.12, 0.72)
ax.set_yticks([-0.1, 0, 0.1, 0.2, 0.3])
ax.legend(loc="upper left", ncol=1, handlelength=0.9, borderpad=0.2, handletextpad=0.3, labelspacing=0.1)
ax.grid(True, axis="y")
# (c) reach of Theorem 2
ax = axs[2]
xr, hold, c1r, c2r, cln = [], [], [], [], []
for sg in SIGT:
    R = [r for r in allth if r["sigma"] == sg]
    xr.append(sg)
    hold.append(100 * np.mean([r["cert_cond"]["all_ok"] for r in R]))
    c1r.append(100 * np.mean([bool(r["cert_cond"].get("c1_ok")) for r in R]))
    c2r.append(100 * np.mean([bool(r["cert_cond"].get("c2_ok")) for r in R]))
    cln.append(100 * np.mean([r["clean_ok"] for r in clean[sg]]) if clean[sg] else np.nan)
ax.plot(xr, cln, color="#888888", lw=0.8, ls=(0, (3, 1.5)), marker="s", ms=2.2, label="noise-free")
ax.plot(xr, c1r, color=fs.BLUE, lw=0.7, marker="^", ms=2.2, label="(C1)")
ax.plot(xr, c2r, color=fs.ORANGE, lw=0.7, marker="v", ms=2.2, label="(C2)")
ax.plot(xr, hold, color=fs.OURS, lw=1.0, marker="o", ms=2.6, label="applies")
ax.set_xscale("log")
ax.set_xticks([1e-4, 1e-3, 1e-2])
ax.set_xticklabels(["10\u207b\u2074", "10\u207b\u00b3", "10\u207b\u00b2"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r"noise $\sigma$")
ax.set_ylabel("fits (%)")
ax.set_ylim(-3, 138)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(loc="upper center", ncol=2, handlelength=1.0, borderpad=0.2, handletextpad=0.25,
          labelspacing=0.15, columnspacing=0.4)
ax.grid(True, axis="y")
# (d) blind search: residual-to-noise ratio of every candidate, sigma = 1e-3
ax = axs[3]
TSL = [("cart-pole, friction", "cart-pole, friction"), ("cart-pole, no friction", "cart-pole, no fric."),
       ("spherical pendulum on a cart", "sph. pend. on cart"), ("particle, polar coordinates", "polar particle"),
       ("coupled momentum form", "coupled form"), ("double pendulum", "double pendulum"),
       ("metric diag(1+y^2,1)", "curved metric")]
for i, (key, _) in enumerate(TSL):
    runs = ts_[key]["runs"]["0.001"]
    cands = list(runs[0]["cands"])
    for j, cnm in enumerate(cands):
        med = float(np.median([x["cands"][cnm]["ratio"] for x in runs]))
        acc = np.mean([x["cands"][cnm]["accept"] for x in runs]) >= 0.5
        tru = cnm in TS_TRUE[key]
        xj = i + (j - (len(cands) - 1) / 2) * min(0.06, 0.6 / max(len(cands), 1))
        ax.plot([xj], [med], ls="none", marker="*" if tru else "o", ms=4.2 if tru else 2.2,
                mfc=(fs.OURS if acc else "white") if tru else ("#555555" if acc else "#bbbbbb"),
                mec=fs.OURS if tru else "#777777", mew=0.5)
ax.axhline(1.0, color="black", lw=0.5)
ax.set_yscale("log")
ax.set_ylim(0.3, 3e8)
ax.set_yticks([1, 1e2, 1e4, 1e6])
ax.set_yticklabels(["1", "10\u00b2", "10\u2074", "10\u2076"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks(range(len(TSL)))
ax.set_xticklabels([l for _, l in TSL], fontsize=fs.T4, rotation=35, ha="right", rotation_mode="anchor")
ax.set_xlim(-0.6, len(TSL) - 0.4)
ax.axvspan(4.5, len(TSL) - 0.4, color="#f0f0f0", lw=0)
ax.set_ylabel(r"$\mathrm{RSS}/\mathbb{E}\,\mathrm{RSS}$ (median)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], ls="none", marker="*", ms=4.2, mfc=fs.OURS, mec=fs.OURS, label="true coordinate"),
                   Line2D([], [], ls="none", marker="o", ms=2.2, mfc="#bbbbbb", mec="#777777", label="other candidate")],
          loc="upper left", handletextpad=0.2, borderpad=0.2, labelspacing=0.2, ncol=2, columnspacing=0.6,
          bbox_to_anchor=(0.0, 1.0))
ax.text(5.5, 1.6, "curved", fontsize=fs.T4, ha="center", va="bottom")
for i_, ax_ in enumerate(axs):
    ax_.text(-0.02, 1.04, f"({'abcd'[i_]})", transform=ax_.transAxes, fontsize=fs.T1, fontweight="bold",
             ha="right", va="bottom")
fs.save(fig, os.path.join(FIG, "fig_results_core"))

# --- fault detection (EQ-6): macros and supplement table
fd = json.load(open(os.path.join(RT, "fault_detect.json")))
fa_, fb_ = fd["sim"], fd["silverbox"]
FDM = {"weak, CWS": "W", "strong, CWS": "SC", "strong, SINDy": "SS"}
for n, tg in FDM.items():
    macro("FDFar" + tg, 100 * fa_["far_healthy"][n], "%.0f")
    rates = [fa_["detect"][k][n]["rate"] for k in fa_["detect"] if not k.startswith("joint")]
    macro("FDMaxRate" + tg, 100 * max(rates), "%.0f")
    macro("FDMinRate" + tg, 100 * min(rates), "%.0f")
def _d(key, n, f="rate"):
    return fa_["detect"][key][n][f]
macro("FDActTwoRate", 100 * _d("actuator|0.02", "weak, CWS"), "%.0f")
macro("FDActTwoDelay", _d("actuator|0.02", "weak, CWS", "median_delay"), "%.1f")
macro("FDActTenDelay", _d("actuator|0.1", "weak, CWS", "median_delay"), "%.1f")
macro("FDFricHalfRate", 100 * _d("friction|0.5", "weak, CWS"), "%.0f")
macro("FDFricHalfDelay", _d("friction|0.5", "weak, CWS", "median_delay"), "%.1f")
macro("FDJointRate", 100 * max(_d(k, "weak, CWS") for k in fa_["detect"] if k.startswith("joint")), "%.0f")
macro("FDSeeds", fa_["seeds"], "%d")
macro("FDWin", fa_["win"], "%.1f")
macro("FDTau", fa_["tau"], "%.1f")
macro("FDSBFarLin", 100 * fb_["far"]["weak, linear"]["frac"], "%.1f")
macro("FDSBFarSindy", 100 * fb_["far"]["strong, SINDy"]["frac"], "%.1f")
macro("FDSBFarCWS", 100 * fb_["far"]["weak, CWS"]["frac"], "%.0f")
assert not fb_["far"]["weak, CWS"]["any"]
macro("FDSBOffOneRate", 100 * fb_["detect"]["offset|0.001"]["weak, CWS"]["rate"], "%.0f")
macro("FDSBOffOneDelay", 1e3 * fb_["detect"]["offset|0.001"]["weak, CWS"]["median_delay"], "%.0f")
macro("FDSBGainFiveRate", 100 * fb_["detect"]["gain|0.05"]["weak, CWS"]["rate"], "%.0f")
macro("FDSBGainFiveDelay", fb_["detect"]["gain|0.05"]["weak, CWS"]["median_delay"], "%.1f")
macro("FDSBGainTwoRate", 100 * fb_["detect"]["gain|0.02"]["weak, CWS"]["rate"], "%.0f")
macro("FDSBOnsets", 8, "%d")
FDL = {"actuator": "actuator gain loss", "friction": "cart friction increase", "joint": "pole-joint damping"}
def _sz(f_, v):
    return {"actuator": f"{100*v:.0f}\\%", "friction": f"+{100*v:.0f}\\%", "joint": f"$d={v:g}$"}[f_]
L = [r"\begin{tabular}{@{}ll|cc|cc|cc@{}}", r"\toprule",
     r"\textbf{Fault} & \textbf{Size} & \multicolumn{2}{>{\columncolor{wfsOurs}}c|}{\textbf{weak, \CWS}} & "
     r"\multicolumn{2}{>{\columncolor{wfsAHead}}c|}{strong, \CWS} & \multicolumn{2}{>{\columncolor{wfsAHead}}c@{}}{strong, SINDy} \\",
     r" & & det. & delay & det. & delay & det. & delay \\", r"\midrule"]
for key in fa_["detect"]:
    f_, v = key.split("|")
    cs = []
    for n in FDM:
        e_ = fa_["detect"][key][n]
        cs += [f"{100*e_['rate']:.0f}\\%", "--" if e_["median_delay"] is None else f"{e_['median_delay']:.1f}"]
    L.append(f"{FDL[f_]} & {_sz(f_, float(v))} & " + " & ".join(cs) + r" \\")
L.append(r"\midrule")
L.append(r"healthy records & -- & \multicolumn{2}{c|}{" + f"{100*fa_['far_healthy']['weak, CWS']:.0f}\\% alarm" + "} & "
         + r"\multicolumn{2}{c|}{" + f"{100*fa_['far_healthy']['strong, CWS']:.0f}\\% alarm" + "} & "
         + r"\multicolumn{2}{c@{}}{" + f"{100*fa_['far_healthy']['strong, SINDy']:.0f}\\% alarm" + r"} \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_fault_sim.tex", L)
FBM = ["weak, CWS", "weak, linear", "strong, SINDy"]
L = [r"\begin{tabular}{@{}ll|cc|cc|cc@{}}", r"\toprule",
     r"\textbf{Sensor fault} & \textbf{Size} & \multicolumn{2}{>{\columncolor{wfsOurs}}c|}{\textbf{weak, \CWS}} & "
     r"\multicolumn{2}{>{\columncolor{wfsAHead}}c|}{weak, linear} & \multicolumn{2}{>{\columncolor{wfsAHead}}c@{}}{strong, SINDy} \\",
     r" & & det. & delay & det. & delay & det. & delay \\", r"\midrule"]
for key in fb_["detect"]:
    f_, v = key.split("|")
    sz = f"{100*float(v):g}\\%" if f_ == "gain" else f"{1e3*float(v):g}\\,mV"
    cs = []
    for n in FBM:
        e_ = fb_["detect"][key][n]
        cs += [f"{100*e_['rate']:.0f}\\%", "--" if e_["median_delay"] is None else f"{e_['median_delay']:.2f}"]
    L.append(f"output {f_} & {sz} & " + " & ".join(cs) + r" \\")
L.append(r"\midrule")
L.append(r"fault-free record & -- & " + " & ".join(r"\multicolumn{2}{c" + ("|" if i < 2 else "@{}") + "}{" +
         f"{100*fb_['far'][n]['frac']:.1f}\\% of time" + "}" for i, n in enumerate(FBM)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_fault_sb.tex", L)

# --- pilot-study tables, relabeled for the paper
for src, dst in (("tab_highnoise.tex", "tab_highnoise_core.tex"), ("base_implicit.tex", "base_implicit_core.tex"),
                 ("tab_ablation.tex", "tab_ablation_core.tex")):
    txt = open(os.path.join(TAB, src)).read()
    txt = (txt.replace("WFS+R", "Pilot+EB").replace("WFS (primary)", "Pilot")
              .replace("(Config.\\ R)", "(Pilot+EB)").replace("Config.\\ R", "Pilot+EB")
              .replace("\nR, ", "\nPilot+EB, ")
              .replace("WFS", "Pilot").replace("Primary (Gibbs + pruning)", "Pilot (Gibbs + pruning)")
              .replace("Primary", "Pilot").replace("primary", "pilot").replace("\\WFS", "Pilot"))
    assert "WFS" not in txt and "wfs-ode" not in txt.lower() and "Config" not in txt, src
    open(os.path.join(TAB, dst), "w").write(txt)

with open(os.path.join(PAP, "numbers_core.tex"), "w") as f:
    f.write("% generated by code/make_core_assets.py -- do not edit\n")
    for k, v in sorted(MAC.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("supplement tables written", len(MAC))
