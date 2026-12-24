import numpy as np, _paths  # noqa
from baselib import make_data, sigma_hat
from wfsel.systems import ALL_SYSTEMS
rat = {0.01: [], 0.05: []}
for s in ALL_SYSTEMS:
    for sig in (0.01, 0.05):
        sysd, t, X, Xc = make_data(s.name, sig, 3)
        r = [sigma_hat(X[:, c]) / (sig * Xc[:, c].std()) for c in range(X.shape[1])]
        rat[sig] += r
        if max(abs(np.log(r))) > np.log(1.25):
            print(f"  {s.name:20s} sigma={sig}: ratios {np.round(r,2)}")
for sig, r in rat.items():
    print(f"sigma={sig}: sigma_hat/sigma median {np.median(r):.3f}, min {min(r):.2f}, max {max(r):.2f}, n={len(r)}")
