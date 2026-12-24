"""Monte-Carlo check of the complete first-order residual covariance.
For fixed clean trajectory and true coefficients, draw noise many times and
compare the empirical covariance of r = b(y) - A(y) xi* with C_R."""
import numpy as np, sys
import _paths  # noqa
from baselib import make_data, deployed_design, full_residual_cov, ols_cov, nominal_z
from wfsel.systems import add_noise

for name, sig in (("spring_mass_damper", 0.01), ("var_inertia_cubic", 0.01),
                  ("lotka_volterra", 0.01), ("var_inertia_cubic", 0.05)):
    sysd, t, X0n, Xc = make_data(name, 0.0, 0)
    e = 0
    des0 = deployed_design(sysd, t, Xc, e, 0.0)
    names = des0["names"]
    xi = np.zeros(len(names))
    for k, v in sysd.truth[e].items():
        xi[names.index(k)] = v
    supp = xi != 0
    sig_c = [sig * Xc[:, c].std() for c in range(Xc.shape[1])]
    C = full_residual_cov(des0, t, Xc, e, xi, sig_c, supp)
    R, cover, n = [], 0, 0
    for rep in range(300):
        rng = np.random.default_rng(1000 + rep)
        Xn = Xc + rng.standard_normal(Xc.shape) * np.array(sig_c)[None, :]
        des = deployed_design(sysd, t, Xn, e, sig)   # debiased design, as deployed
        R.append(des["b"] - des["A"] @ xi)
        Cn = full_residual_cov(des, t, Xn, e, xi, sig_c, supp)  # plug-in at y
        est, se = ols_cov(des["A"], des["b"], supp, Cn)
        for j in np.where(supp)[0]:
            n += 1
            cover += abs(est[j] - xi[j]) <= nominal_z(0.9) * se[j]
    R = np.array(R)
    Emp = np.cov(R.T)
    d_ratio = np.median(np.diag(Emp) / np.diag(C))
    off = np.corrcoef(Emp[np.triu_indices_from(Emp, 1)], C[np.triu_indices_from(C, 1)])[0, 1]
    print(f"{name:20s} sigma={sig}: median diag ratio emp/analytic={d_ratio:.3f}, "
          f"offdiag corr={off:.3f}, mean resid/sd={np.abs(R.mean(0)).mean()/np.sqrt(np.diag(C)).mean():.3f}, "
          f"oracle-support coverage@90%={cover/n:.3f} (n={n})")
