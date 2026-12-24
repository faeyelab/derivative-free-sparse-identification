"""Five supplementary tables of the pilot study, built from the stored result files and the
benchmark definitions.

  tab_systems.tex    the benchmark systems with their ground-truth equations
  tab_kappa.tex      restricted condition number and coherence with and without the atom x'
  tab_ablation.tex   component ablation of the pilot pipeline
  tab_highnoise.tex  high-noise stress test, sigma = 0.1, 0.2, 0.5
  base_implicit.tex    implicit-relation comparison (vector-field error and implicit F1)

make_core_assets.py relabels these tables for the paper (files *_core.tex), so run this
script first.
Reads ../../wfsel_core/results/{main,parity,ablation}_grid.jsonl, highnoise.jsonl, kappa.jsonl and
../results_base/{highnoise_map,sindypi_implicit}.jsonl.
Run: python code/make_pilot_tables.py  (writes paper/tables/)"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.environ.get("WFS_CORE", os.path.join(os.path.dirname(ROOT), "wfsel_core"))
RES = os.path.join(CORE, "results")
RB = os.path.join(ROOT, "results_base")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(TAB, exist_ok=True)
sys.path.insert(0, CORE)
from wfsel.systems import ALL_SYSTEMS, SYSTEMS_BY_NAME  # noqa: E402

SIG = [0.0, 1e-3, 1e-2, 5e-2]
DISP = {"SINDy": "SINDy", "WeakSINDy": "WSINDy", "SINDy-PI": "SINDy-PI", "SR3": "SR3",
        "E-SINDy": "E-SINDy", "ARGOS": "ARGOS", "WFS": "WFS",
        "WeakSINDy-par": "WSINDy-par", "BayesSINDy": "Strong-form Bayes", "WFS+R": "Config.\\ R"}


def load(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                out.append(r)
    return out


def sysmean(rows, key="f1"):
    per = defaultdict(list)
    for r in rows:
        per[(r["system"], r["sigma"], r["seed"])].append(r[key])
    return {k: float(np.mean(v)) for k, v in per.items()}


def mean_f1(rows):
    v = list(sysmean(rows).values())
    return float(np.mean(v)) if v else float("nan")


def f2(v):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def bold_if(s, cond):
    if not cond:
        return s
    return r"\textbf{\boldmath" + s + "}" if "$" in s else r"\textbf{" + s + "}"


def g3(v):
    if v == 0:
        return "0"
    if v < 0.01:
        e = int(math.floor(math.log10(v)))
        return f"${v / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"
    return f"{v:.3g}"


def write(name, lines):
    with open(os.path.join(TAB, name), "w") as f:
        f.write("\n".join(lines) + "\n")


main = load(os.path.join(RES, "main_grid.jsonl"))
par = [r for r in load(os.path.join(RES, "parity_grid.jsonl")) if r.get("method") != "WFS-L1"]
abl = load(os.path.join(RES, "ablation_grid.jsonl"))

# ---------------------------------------------------------------- ablation
XDOT_SYS = {"spring_mass_damper", "simple_pendulum", "pendulum_drag", "driven_duffing"}


def _keep(r, groups):
    if groups is None:
        return True
    if groups == ("second_order", "stiff_driven"):
        return r["system"] in XDOT_SYS
    return r.get("group") in groups


def abl_row(method, groups=None, src=None):
    src = abl if src is None else src
    return [mean_f1([r for r in src if r["method"] == method and r["sigma"] == s and _keep(r, groups)])
            for s in SIG]


def med_time(method, src=None, groups=None):
    src = abl if src is None else src
    v = [r["runtime"] for r in src if r["method"] == method and _keep(r, groups)]
    return float(np.median(v)) if v else float("nan")


blocks = [
    (r"\textbf{All 20 systems}", None, [
        ("WFS-MAP", "Primary (Gibbs + pruning)", True),
        ("WFS-noBoot", "+ EBIC refinement", False),
        ("WFS", "+ EBIC and bootstrap (Config.\\ R)", False),
        ("WFS-L1", "R, single scale ($L{=}1$)", False),
        ("WFS-noEIV", "R, without column debiasing", False),
        ("WFS-GLS", "R, whitened selection", False),
        ("WFS-VI", "Variational (no Gibbs)", False),
        ("BayesSINDy", "R, strong form (Strong-form Bayes)", False)]),
    (r"\textbf{Second-order and driven Duffing} (only atom $\dot x$)",
     ("second_order", "stiff_driven"), [
        ("WFS-MAP", "Primary", True),
        ("WFS", "Config.\\ R", False),
        ("WFS-noDeriv", "R, without the atom $\\dot x$", False)]),
    (r"\textbf{Conservation-law group}", ("conservation",), [
        ("WFS-MAP", "Primary", True),
        ("WFS", "Config.\\ R", False),
        ("WFS-noDeriv", "R, without $k{=}1$ atoms", False),
        ("WFS-noTotDev", "R, without $k{=}2$ atoms", False)]),
]
L = [r"\begin{tabular}{@{}l>{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c"
     r">{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c|"
     r">{\columncolor{wfsBBody}}c@{}}",
     r"\toprule",
     r"\multirow{2}{*}{\textbf{Variant}} & "
     r"\multicolumn{4}{>{\columncolor{wfsAHead}}c|}{\textbf{Support F1 at noise} $\boldsymbol{\sigma}$} & "
     r"\multicolumn{1}{>{\columncolor{wfsBHead}}c}{\textbf{Time}} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
     r" & $0$ & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & (s) \\",
     r"\midrule"]
for bi, (title, groups, rows) in enumerate(blocks):
    L.append(r"\rowcolor{" + ["wfsCHead", "wfsBHead", "wfsAHead"][bi] + r"}\multicolumn{6}{@{}l}{" + title + r"} \\")
    for m, lab, ref in rows:
        if m == "BayesSINDy":
            vals, t = abl_row(m, groups, src=par), med_time(m, src=par)
        else:
            vals, t = abl_row(m, groups), med_time(m, groups=groups)
        line = lab + " & " + " & ".join(f2(v) for v in vals) + f" & {t:.2f}" + r" \\"
        L.append((r"\rowcolor{wfsOurs}" if ref else "") + line)
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_ablation.tex", L)

# ---------------------------------------------------------------- high noise
hn = load(os.path.join(RES, "highnoise.jsonl"))
hn = [dict(r, method="WFS+R") if r.get("method") == "WFS" else r for r in hn]
hn += [dict(r, method="WFS") for r in load(os.path.join(RB, "highnoise_map.jsonl"))]
HN_M = ["WFS", "WFS+R", "WeakSINDy-par", "BayesSINDy", "WeakSINDy", "SINDy",
        "SINDy-PI", "SR3", "E-SINDy", "ARGOS"]
hsig = [0.1, 0.2, 0.5]
hcell = {m: [mean_f1([r for r in hn if r["method"] == m and abs(r["sigma"] - s) < 1e-12]) for s in hsig]
         for m in HN_M}
hbest = [max(round(hcell[m][j], 2) for m in HN_M) for j in range(3)]
L = [r"\begin{tabular}{@{}l>{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c"
     r">{\columncolor{wfsABody}}c@{}}", r"\toprule",
     r"\textbf{Method} & " + " & ".join(
         r"\multicolumn{1}{>{\columncolor{wfsAHead}}c}{$\boldsymbol{\sigma=" + f"{s:g}" + r"}$}"
         for s in hsig) + r" \\", r"\midrule"]
for m in HN_M:
    line = DISP[m] + " & " + " & ".join(bold_if(f"{v:.2f}", round(v, 2) == hbest[j])
                                        for j, v in enumerate(hcell[m])) + r" \\"
    L.append((r"\rowcolor{wfsOurs}" if m == "WFS" else "") + line)
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_highnoise.tex", L)

# ---------------------------------------------------------------- implicit relations
PRIM = [dict(r, method="WFS") for r in abl if r["method"] == "WFS-MAP"]
FULL = [dict(r, method="WFS+R") for r in abl if r["method"] == "WFS"]
grid = [r for r in main if r["method"] != "WFS"] + par + PRIM + FULL


def full_state(sysd, seed):
    rng = np.random.default_rng(seed)
    x0 = sysd.x0 * (1.0 + sysd.x0_jitter * rng.standard_normal(sysd.x0.shape))
    t = np.linspace(0.0, sysd.T, int(round(sysd.T / sysd.dt)) + 1)
    sol = solve_ivp(sysd.rhs, (t[0], t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-12)
    S = sol.y.T
    acc = np.array([sysd.rhs(tt, s)[1] for tt, s in zip(t, S)])
    return t, S[:, 0], S[:, 1], acc


BASE = {"1": lambda x: np.ones_like(x), "x": lambda x: x, "sin(x)": np.sin, "cos(x)": np.cos}
for k in range(2, 6):
    BASE["x^%d" % k] = (lambda x, k=k: x ** k)
MULT = {"1": lambda v, a: np.ones_like(v), "xd": lambda v, a: v,
        "xd^2": lambda v, a: v ** 2, "xdd": lambda v, a: a}


def expand(name):
    """explicit library term -> list of (implicit monomial key, factor)."""
    if name.startswith("D2["):
        p = int(name[5])   # D2[x^p/p]
        return [((("x^%d" % (p - 2)) if p > 3 else ("x" if p == 3 else "1"), "xd^2"), p - 1),
                ((("x^%d" % (p - 1)) if p > 2 else "x", "xdd"), 1.0)]
    m = {"x'": [(("1", "xd"), 1.0)], "x x'": [(("x", "xd"), 1.0)],
         "x^2 x'": [(("x^2", "xd"), 1.0)], "cos(wt)": [(("cos(wt)", "1"), 1.0)],
         "sin(wt)": [(("sin(wt)", "1"), 1.0)]}
    return m.get(name, [((name, "1"), 1.0)])


def relation_from_explicit(coefs):
    """x'' - sum c_j phi_j = 0 as {monomial: coefficient}."""
    rel = defaultdict(float)
    rel[("1", "xdd")] += 1.0
    for n, c in coefs.items():
        for key, f in expand(n):
            rel[key] -= c * f
    return {k: v for k, v in rel.items() if abs(v) > 1e-12}


def implied_acc(rel, x, v, t, omega):
    a_coef = np.zeros_like(x)
    rest = np.zeros_like(x)
    for (bn, mn), c in rel.items():
        if bn in ("cos(wt)", "sin(wt)"):
            bval = (np.cos if bn.startswith("cos") else np.sin)(omega * t)
        else:
            bval = BASE[bn](x)
        if mn == "xdd":
            a_coef += c * bval
        else:
            rest += c * bval * MULT[mn](v, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -rest / a_coef


pi = load(os.path.join(RB, "sindypi_implicit.jsonl"))
vf, f1i, cache = defaultdict(list), defaultdict(list), {}
for r in pi + [r for r in grid if r["method"] in ("WFS", "SINDy-PI", "WeakSINDy-par")
               and SYSTEMS_BY_NAME[r["system"]].second_order]:
    sysd = SYSTEMS_BY_NAME[r["system"]]
    key = (r["system"], r["seed"])
    if key not in cache:
        cache[key] = full_state(sysd, r["seed"])
    t, x, v, a = cache[key]
    if "relation" in r:
        rel = {tuple(k.split("|")): c for k, c in r["relation"].items()}
    else:
        rel = relation_from_explicit(r.get("pred", {}))
    truth = relation_from_explicit(sysd.truth[0])
    ah = implied_acc(rel, x, v, t, sysd.omega)
    err = float(np.sqrt(np.nanmean((ah - a) ** 2)) / np.std(a)) if np.isfinite(ah).mean() > 0.9 else np.inf
    vf[(r["method"], r["sigma"])].append(min(err, 10.0))
    Sp, St = set(rel), set(truth)
    tp = len(Sp & St)
    f1i[(r["method"], r["sigma"])].append(0.0 if tp == 0 else 2 * tp / (len(Sp) + len(St)))
MS = [("WFS", "WFS (primary)"), ("WeakSINDy-par", "WSINDy-par"),
      ("SINDy-PI", "SINDy-PI, state library"), ("SINDy-PI-implicit", "SINDy-PI, implicit library"),
      ("SINDy-implicit-rhs", "SINDy, implicit RHS")]
L = [r"\begin{tabular}{@{}l>{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c"
     r">{\columncolor{wfsABody}}c|>{\columncolor{wfsBBody}}c@{}}", r"\toprule",
     r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{4}{>{\columncolor{wfsAHead}}c|}{\textbf{Median vector-field error at} $\boldsymbol\sigma$} & "
     r"\multicolumn{1}{>{\columncolor{wfsBHead}}c}{\textbf{Implicit F1}} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
     r" & $0$ & $10^{-3}$ & $10^{-2}$ & $5{\times}10^{-2}$ & all $\sigma$ \\", r"\midrule"]
for m, lab in MS:
    vals = [np.median(vf[(m, s)]) if vf[(m, s)] else np.nan for s in SIG]
    fall = np.mean([x for s in SIG for x in f1i[(m, s)]]) if any(f1i[(m, s)] for s in SIG) else np.nan
    L.append((r"\rowcolor{wfsOurs}" if m == "WFS" else "") + lab + " & " +
             " & ".join(g3(v) if np.isfinite(v) else "--" for v in vals) + f" & {fall:.2f}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("base_implicit.tex", L)

# ---------------------------------------------------------------- condition numbers
SNAME = {"spring_mass_damper": "Spring--mass damper",
         "simple_pendulum": "Simple pendulum", "pendulum_drag": "Pendulum, drag",
         "linear_damped_osc": "Linear damped osc.", "cubic_damped_osc": "Cubic damped osc.",
         "lorenz": "Lorenz", "hopf": "Hopf", "van_der_pol": "Van der Pol",
         "fitzhugh_nagumo": "FitzHugh--Nagumo",
         "lotka_volterra": "Lotka--Volterra",
         "hindmarsh_rose": "Hindmarsh--Rose", "selkov": "Sel'kov",
         "brusselator": "Brusselator", "morris_lecar": "Morris--Lecar",
         "roessler": "R\\\"ossler", "oregonator": "Oregonator",
         "driven_duffing": "Driven Duffing",
         "var_inertia_cubic": "Variable inertia",
         "var_mass_linear": "Variable mass",
         "inertia_pendulum": "Inertia pendulum"}
kp = load(os.path.join(RES, "kappa.jsonl"))
L = [r"\begin{tabular}{@{}l>{\columncolor{wfsABody}}c>{\columncolor{wfsABody}}c|"
     r">{\columncolor{wfsBBody}}c>{\columncolor{wfsBBody}}c@{}}", r"\toprule",
     r"\textbf{System} & "
     r"\multicolumn{2}{>{\columncolor{wfsAHead}}c|}{$\boldsymbol{\kappa_S}$} & "
     r"\multicolumn{2}{>{\columncolor{wfsBHead}}c}{\textbf{Coherence}} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r" & with $\dot x$ & without & with $\dot x$ & without \\", r"\midrule"]
for s in ["spring_mass_damper", "simple_pendulum", "pendulum_drag", "driven_duffing", "hopf"]:
    w = [r for r in kp if r["system"] == s and r["sigma"] == 1e-2 and r["deriv_cols"]]
    wo = [r for r in kp if r["system"] == s and r["sigma"] == 1e-2 and not r["deriv_cols"]]
    L.append(SNAME[s] + " & " +
             f"{np.mean([r['kappa_S'] for r in w]):.3f} & "
             f"{np.mean([r['kappa_S'] for r in wo]):.3f} & "
             f"{np.mean([r['coherence'] for r in w]):.2f} & "
             f"{np.mean([r['coherence'] for r in wo]):.2f}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_kappa.tex", L)


# ---------------------------------------------------------------- benchmark systems
def term_tex(name):
    if name.startswith("D2["):
        a, b = name[3:-1].split("/")
        return r"\tfrac{d^2}{dt^2}\tfrac{" + a + "}{" + b + "}"
    m = {"x'": r"\dot x", "sin(x)": r"\sin x", "cos(x)": r"\cos x",
         "cos(wt)": r"\cos\omega t", "sin(wt)": r"\sin\omega t",
         "exp(-x)": r"e^{-x}", "1": ""}
    if name in m:
        return m[name]
    return name.replace(" ", "")


def coef_tex(c):
    a = abs(c)
    if a >= 1000 or a < 0.01:
        e = int(math.floor(math.log10(a)))
        return f"{a / 10 ** e:.3g}{{\\times}}10^{{{e}}}"
    return f"{a:.4g}"


def eq_tex(lhs, truth):
    out = []
    for k, (name, c) in enumerate(sorted(truth.items(), key=lambda kv: (kv[0] != "1", kv[0]))):
        t = term_tex(name)
        cs = coef_tex(c)
        if t and cs == "1":
            cs = ""
        piece = (cs + t) if t else cs
        sign = "-" if c < 0 else ("+" if k else "")
        out.append(f"{sign}{piece}")
    return f"{lhs}={''.join(out)}"


CH = ["x", "y", "z"]
GLET = {"second_order": "2nd", "canonical": "Can.", "extra_first": "1st",
        "stiff_driven": "S/F", "conservation": "Cons."}
L = [r"\begin{tabular}{@{}llp{4.25in}cc@{}}", r"\toprule",
     r"\textbf{System} & \textbf{Group} & \textbf{Ground-truth equations} & "
     r"\textbf{Obs.} & $\boldsymbol{T,\ \Delta t}$ \\", r"\midrule"]
for sysd in ALL_SYSTEMS:
    if sysd.second_order:
        eqs = [eq_tex(r"\ddot x", sysd.truth[0])]
        obs = "$x$"
    else:
        eqs = [eq_tex(r"\dot " + CH[i], tr) for i, tr in enumerate(sysd.truth)]
        obs = "$" + ",".join(CH[:len(sysd.truth)]) + "$"
    extra = (rf", $\omega={sysd.omega:g}$" if "cos(wt)" in str(sysd.truth) else "")
    L.append(f"{SNAME.get(sysd.name, sysd.name)} & {GLET[sysd.group]} & "
             "$" + r",\ ".join(eqs) + "$" + extra +
             f" & {obs} & ${sysd.T:g}$, ${sysd.dt:g}$ \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_systems.tex", L)
print("wrote tab_systems.tex, tab_kappa.tex, tab_ablation.tex, tab_highnoise.tex, base_implicit.tex")
