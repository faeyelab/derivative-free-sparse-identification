"""Numbers and tables of the EMPS estimator comparison (IDIM-IV, DIDIM, wider grids, bootstrap)
and of the crane study at equal false-alarm rates.

Reads
  results_mssp/emps_extra.jsonl         IDIM-IV, DIDIM, wider tuning grids (emps_extra.py)
  results_mssp/emps_noise.jsonl         original noise study (for the grid comparison)
  results_mssp/emps_noise_matched.jsonl matched-filter controls on the original grid
  results_mssp/emps_clean_valsim.npz    clean-record closed-loop forces on the cross-test record
  results_mssp/fault_detect.json        crane fault detection with per-seed maxima (fault_detect.py)
Writes
  paper/numbers_mssp_extra.tex, paper/tables/tab_emps_extra.tex, paper/tables/tab_fault_eqfar.tex
Run:  python code/make_mssp_extra.py"""
import collections
import json
import os

import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RM = os.path.join(ROOT, "results_mssp")
PAP = os.path.join(ROOT, "paper")
TAB = os.path.join(PAP, "tables")
MAC = {}
RNG = np.random.default_rng(20261223)


def macro(name, val, fmt="%.2f"):
    MAC[name] = fmt % val if not isinstance(val, str) else val


def load(name):
    return [json.loads(x) for x in open(os.path.join(RM, name))]


# ------------------------------------------------------------------ EMPS: estimators and grids
X = load("emps_extra.jsonl")
N0 = load("emps_noise.jsonl")
NM = load("emps_noise_matched.jsonl")
SIG = sorted({r["sigma"] for r in X})
byX = collections.defaultdict(list)
for r in X:
    byX[r["sigma"]].append(r)
by0 = collections.defaultdict(list)
for r in N0:
    by0[r["sigma"]].append(r)
byM = collections.defaultdict(list)
for r in NM:
    byM[r["sigma"]].append(r)


def mean_of(recs, m, key="sim_val_F"):
    v = [r["methods"][m][key] for r in recs if m in r["methods"]]
    return float(np.mean(v)), float(np.max(v)), len(v)


def mass_of(recs, m):
    v = [(r["methods"][m]["physical"] or {}).get("M", np.nan) for r in recs if m in r["methods"]]
    return float(np.nanmean(v)), float(np.nanstd(v))


def tuned_mode(recs, m):
    c = collections.Counter(str(r["methods"][m]["tuned"]) for r in recs if m in r["methods"])
    return c.most_common(1)[0][0]


clean = byX[0.0][0]
for tag, m in (("IvSym", "IDIM-IV (tuned)"), ("IvAsym", "IDIM-IV, asymmetric (tuned)"),
               ("DidimSym", "DIDIM"), ("DidimAsym", "DIDIM, asymmetric")):
    macro("Emps%sSimF" % tag, clean["methods"][m]["sim_val_F"])
    macro("Emps%sCtv" % tag, clean["methods"][m]["ctv_val"])
    macro("Emps%sM" % tag, clean["methods"][m]["physical"]["M"])
macro("DidimIters", max(len(v) for v in clean["didim_steps"].values()), "%d")

top = max(SIG)
for tag, m in (("IvSym", "IDIM-IV (tuned)"), ("IvAsym", "IDIM-IV, asymmetric (tuned)"),
               ("CWSWide", "CWS, wide grid"), ("MSTLSWide", "MSTLS (WSINDy), wide grid"),
               ("IdimAsymTunedWide", "IDIM-LS, asymmetric, tuned, wide grid"),
               ("IdimAsymMatchedWide", "IDIM-LS, asymmetric, matched filter, wide grid")):
    mu, mx, _ = mean_of(byX[top], m)
    macro("NoiseThousand%sF" % tag, mu)
    macro("NoiseThousand%sFmax" % tag, mx)
    macro("NoiseThousand%sM" % tag, mass_of(byX[top], m)[0], "%.1f")
    macro("NoiseThousand%sMsd" % tag, mass_of(byX[top], m)[1], "%.1f")
    macro("NoiseThousand%sTuned" % tag, tuned_mode(byX[top], m).replace(".0", ""), "%s")
for tag, m in (("IvAsym", "IDIM-IV, asymmetric (tuned)"),):
    for sg, nm in ((3e-5, "Thirty"), (1e-4, "Hundred"), (3e-4, "ThreeHundred")):
        macro("Noise%s%sF" % (nm, tag), mean_of(byX[sg], m)[0])
        macro("Noise%s%sM" % (nm, tag), mass_of(byX[sg], m)[0], "%.1f")

# effect of the wider grids: largest change of the mean error over the noise levels
pairs = [("CWS", "CWS, wide grid", by0), ("MSTLS (WSINDy)", "MSTLS (WSINDy), wide grid", by0),
         ("IDIM-LS, asymmetric (tuned)", "IDIM-LS, asymmetric, tuned, wide grid", by0),
         ("IDIM-LS, asymmetric, matched filter (tuned)", "IDIM-LS, asymmetric, matched filter, wide grid",
          byM)]
for tag, (old, new, src) in zip(("CWS", "MSTLS", "IdimAsymTuned", "IdimAsymMatched"), pairs):
    d = [mean_of(byX[sg], new)[0] - mean_of(src[sg], old)[0] for sg in SIG if sg > 0]
    macro("Grid%sMaxChange" % tag, max(abs(x) for x in d))
cws_new = collections.Counter(str(r["methods"]["CWS, wide grid"]["tuned"]) for sg in SIG for r in byX[sg])
wide = sum(v for k, v in cws_new.items() if k in ("[80, 160, 320]", "[100, 200, 400]"))
macro("GridCWSWidePct", 100 * wide / sum(cws_new.values()), "%.0f")
# at 1 mm: how often the tuned choices sit at the edge of the wide grids
_x1 = byX[1e-3]
macro("GridIdimEdgeN", sum(r["methods"]["IDIM-LS, asymmetric, tuned, wide grid"]["tuned"] == 1.0 for r in _x1), "%d")
macro("GridCWSEdgeN", sum(list(r["methods"]["CWS, wide grid"]["tuned"]) == [100, 200, 400] for r in _x1), "%d")
macro("GridEdgeDraws", len(_x1), "%d")

# supplementary table: estimators and grids against noise
ROWS = [("CWS, wide grid", "\\CWS, wider grid"), ("MSTLS (WSINDy), wide grid", "MSTLS, wider grid"),
        ("IDIM-LS, tuned, wide grid", "IDIM-LS, sym., tuned, wider grid"),
        ("IDIM-LS, asymmetric, tuned, wide grid", "IDIM-LS, asym., tuned, wider grid"),
        ("IDIM-LS, matched filter, wide grid", "IDIM-LS, sym., matched, wider grid"),
        ("IDIM-LS, asymmetric, matched filter, wide grid", "IDIM-LS, asym., matched, wider grid"),
        ("IDIM-IV (tuned)", "IDIM-IV, sym., tuned"), ("IDIM-IV, asymmetric (tuned)", "IDIM-IV, asym., tuned")]
lev = [s for s in SIG if s > 0]
hdr = " & ".join("%g" % (1e6 * s) for s in lev)
T = ["\\begin{tabular}{@{}l" + "c" * len(lev) + "@{}}", "\\toprule",
     "$\\sigma_q$ ($\\mu$m) & " + hdr + " \\\\", "\\midrule",
     "\\multicolumn{%d}{@{}l}{\\emph{Closed-loop force error $e_F$ on the cross-test record (\\%%), mean (max) over %d draws}} \\\\"
     % (len(lev) + 1, len(byX[lev[0]]))]
for m, lab in ROWS:
    cells = []
    for s in lev:
        mu, mx, _ = mean_of(byX[s], m)
        cells.append("%.2f (%.2f)" % (mu, mx) if mu < 100 else "%.0f (%.0f)" % (mu, mx))
    shade = "\\rowcolor{wfsOurs}" if m.startswith("CWS") else ""
    T.append(shade + lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\midrule", "\\multicolumn{%d}{@{}l}{\\emph{Mass estimate $M$ (kg), mean $\\pm$ s.d.}} \\\\" % (len(lev) + 1)]
for m, lab in ROWS:
    cells = ["%.1f $\\pm$ %.1f" % mass_of(byX[s], m) for s in lev]
    shade = "\\rowcolor{wfsOurs}" if m.startswith("CWS") else ""
    T.append(shade + lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\midrule", "\\multicolumn{%d}{@{}l}{\\emph{Tuned smoothing parameter (most frequent choice)}} \\\\" % (len(lev) + 1)]
for m, lab in ROWS:
    cells = []
    for s in lev:
        v = tuned_mode(byX[s], m)
        cells.append(("%s\\,ms" % v.strip("[]").split(",")[0]) if v.startswith("[") else "%s\\,Hz" % v.replace(".0", ""))
    T.append(lab + " & " + " & ".join(cells) + " \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_emps_extra.tex"), "w").write("\n".join(T) + "\n")

# block bootstrap of the clean cross-test error differences
npz = os.path.join(RM, "emps_clean_valsim.npz")
if os.path.exists(npz):
    Z = np.load(npz)
    F = Z["F"]
    sl = slice(49, None)  # samples 50 to the end, as in the benchmark scripts
    Fm = F[sl]
    blk = 1000
    nb = Fm.size // blk
    idx_blocks = np.arange(nb * blk).reshape(nb, blk)

    def eF(sim, rows):
        r = (Fm - sim[sl])[rows]
        return 100 * np.sqrt(np.sum(r ** 2) / np.sum(Fm[rows] ** 2))

    ref = Z["main: CWS"]
    comps = {"IdimAsym": "main: IDIM-LS, asymmetric friction", "Idim": "main: IDIM-LS (benchmark)",
             "Mstls": "main: MSTLS (WSINDy)", "DidimAsym": "DIDIM, asymmetric",
             "IvAsym": "IDIM-IV, asymmetric (tuned)"}
    B = 2000
    for tag, key in comps.items():
        if key not in Z.files:
            continue
        d = []
        for _ in range(B):
            rows = idx_blocks[RNG.integers(0, nb, nb)].ravel()
            d.append(eF(ref, rows) - eF(Z[key], rows))
        lo, hi = np.percentile(d, [2.5, 97.5])
        macro("Boot%sLo" % tag, lo)
        macro("Boot%sHi" % tag, hi)
    macro("BootBlock", blk / 1000.0, "%.0f")

# ------------------------------------------------------------------ crane: equal false-alarm rates
FD = json.load(open(os.path.join(RM, "fault_detect.json")))["sim"]
if "per_seed" in FD:
    PS = FD["per_seed"]
    ns = len(PS)
    meths = list(PS[0]["healthy_max"])
    macro("FDNSeeds", ns, "%d")

    def cp(k, n):
        lo = beta_dist.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
        hi = beta_dist.ppf(0.975, k + 1, n - k) if k < n else 1.0
        return lo, hi

    keys = list(PS[0]["pre_max"])
    res = {}
    for m in meths:
        hmax = np.array([r["healthy_max"][m] for r in PS])
        # threshold for at most 5% measured false alarms on the healthy test records
        nfa = int(np.floor(0.05 * ns))
        thr = np.sort(hmax)[::-1][nfa] if nfa < ns else hmax.min()
        far = float(np.mean(hmax > thr))
        det = {}
        for k in keys:
            pre = np.array([r["pre_max"][k][m] for r in PS])
            post = np.array([r["post_max"][k][m] for r in PS])
            hit = (pre <= thr) & (post > thr)
            det[k] = (int(hit.sum()), ns)
        res[m] = dict(thr=float(thr), far=far, det=det,
                      clean=float(np.median([r["clean_ratio"][m] for r in PS])),
                      test=float(np.median([r["test_ratio"][m] for r in PS])),
                      test_hi=float(np.percentile([r["test_ratio"][m] for r in PS], 90)))
    tagm = {"weak, CWS": "W", "strong, CWS": "SC", "strong, CWS, same window": "SW", "strong, SINDy": "SS"}
    for m, t in tagm.items():
        r = res[m]
        macro("EqFar%s" % t, 100 * r["far"], "%.0f")
        k, n = r["det"]["actuator|0.02"]
        macro("EqAct%s" % t, 100 * k / n, "%.0f")
        lo, hi = cp(k, n)
        macro("EqAct%sLo" % t, 100 * lo, "%.0f")
        macro("EqAct%sHi" % t, 100 * hi, "%.0f")
        k, n = r["det"]["friction|0.5"]
        macro("EqFric%s" % t, 100 * k / n, "%.0f")
        macro("Clean%s" % t, r["clean"])
        macro("TestRatio%s" % t, r["test"])
        macro("TestRatioHi%s" % t, r["test_hi"])
    FDL = {"actuator": "actuator gain loss", "friction": "trolley friction increase",
           "joint": "suspension-joint damping"}
    cols = [("weak, CWS", "\\textbf{weak, \\CWS}"), ("strong, CWS", "deriv., \\CWS"),
            ("strong, CWS, same window", "deriv., same window"), ("strong, SINDy", "deriv., SINDy")]
    T = ["\\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", "\\toprule",
         "Fault & Size & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for k in keys:
        f_, v = k.split("|")
        sz = ("%g\\%%" % (100 * float(v))) if f_ != "joint" else ("$d=%g$" % float(v))
        if f_ == "friction":
            sz = "+%g\\%%" % (100 * float(v))
        cells = []
        for m, _ in cols:
            kk, n = res[m]["det"][k]
            lo, hi = cp(kk, n)
            cells.append("%.0f\\%% [%.0f, %.0f]" % (100 * kk / n, 100 * lo, 100 * hi))
        T.append("%s & %s & " % (FDL[f_], sz) + " & ".join(cells) + " \\\\")
    T += ["\\midrule", "healthy records & -- & " + " & ".join("%.0f\\%% alarm" % (100 * res[m]["far"]) for m, _ in cols) + " \\\\",
          "noise-free share & -- & " + " & ".join("%.2f" % res[m]["clean"] for m, _ in cols) + " \\\\",
          "test/calibration scale & -- & " + " & ".join("%.2f" % res[m]["test"] for m, _ in cols) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_fault_eqfar.tex"), "w").write("\n".join(T) + "\n")

with open(os.path.join(PAP, "numbers_mssp_extra.tex"), "w") as f:
    f.write("% generated by code/make_mssp_extra.py -- do not edit\n")
    for k, v in sorted(MAC.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("wrote numbers_mssp_extra.tex (%d macros), tab_emps_extra.tex, tab_fault_eqfar.tex" % len(MAC))
