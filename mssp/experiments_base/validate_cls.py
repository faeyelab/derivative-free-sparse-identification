"""Monte-Carlo check: oracle-support coverage of OLS + complete covariance
versus corrected LS + complete covariance."""
import numpy as np
import _paths  # noqa
from baselib import (make_data, deployed_design, full_residual_cov, ols_cov,
                   corrected_ls, nominal_z)

z90 = nominal_z(0.9)
for name, sig in (("var_inertia_cubic", 0.05), ("var_inertia_cubic", 0.01),
                  ("spring_mass_damper", 0.05), ("lorenz", 0.05)):
    sysd, t, _, Xc = make_data(name, 0.0, 0)
    res = {"ols": [0, 0], "cls": [0, 0]}
    bias = {"ols": [], "cls": []}
    neq = 1 if sysd.second_order else 1   # first equation only, for speed
    for e in range(neq):
        des0 = deployed_design(sysd, t, Xc, e, 0.0)
        names = des0["names"]
        xi = np.zeros(len(names))
        for k, v in sysd.truth[e].items():
            xi[names.index(k)] = v
        supp = xi != 0
        sig_c = [sig * Xc[:, c].std() for c in range(Xc.shape[1])]
        for rep in range(150):
            rng = np.random.default_rng(5000 + rep)
            Xn = Xc + rng.standard_normal(Xc.shape) * np.array(sig_c)[None, :]
            des = deployed_design(sysd, t, Xn, e, sig)
            C = full_residual_cov(des, t, Xn, e, xi, sig_c, supp)
            e1, s1 = ols_cov(des["A"], des["b"], supp, C)
            e2, s2 = corrected_ls(des, t, Xn, e, des["A"], des["b"], supp, sig_c)
            for j in np.where(supp)[0]:
                for key, est, se in (("ols", e1, s1), ("cls", e2, s2)):
                    res[key][0] += abs(est[j] - xi[j]) <= z90 * se[j]
                    res[key][1] += 1
                    bias[key].append((est[j] - xi[j]) / se[j])
    print(f"{name:20s} sigma={sig}: coverage OLS {res['ols'][0]/res['ols'][1]:.3f}, "
          f"corrected LS {res['cls'][0]/res['cls'][1]:.3f}; mean z OLS {np.mean(bias['ols']):+.2f}, "
          f"CLS {np.mean(bias['cls']):+.2f}; sd z OLS {np.std(bias['ols']):.2f}, CLS {np.std(bias['cls']):.2f}")
