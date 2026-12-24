"""High-noise stress test.

The main grid stops at sigma = 5e-2.  This study covers a subset spanning all four groups and every method, because the
weak-form projection's structural value is claimed precisely in the
high-noise regime and should be demonstrated there rather than
asserted.
"""

from common import SEEDS, run_grid

SUBSET = ["spring_mass_damper", "pendulum_drag", "lorenz", "hopf",
          "van_der_pol", "lotka_volterra", "brusselator",
          "driven_duffing"]
METHODS = ["WFS", "SINDy", "WeakSINDy", "SINDy-PI", "SR3",
           "E-SINDy", "ARGOS", "BayesSINDy", "WeakSINDy-par"]
HIGH_SIGMAS = [0.1, 0.2, 0.5]

if __name__ == "__main__":
    tasks = []
    for name in SUBSET:
        for sig in HIGH_SIGMAS:
            for seed in SEEDS:
                for m in METHODS:
                    tasks.append((name, m, sig, seed, None))
    print(f"{len(tasks)} cells")
    run_grid(tasks, "highnoise.jsonl")
