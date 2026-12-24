"""Main grid: 17 systems x 4 noise levels x 5 seeds x 8 methods = 2720
runs, plus the parity / derivative-augmented re-runs on the full grid
(library-parity protocol)."""

import sys

from common import (ALL_SYSTEMS, NOISE_LEVELS, SEEDS, run_grid)

# the seven external baselines + WFS
MAIN_METHODS = ["WFS", "SINDy", "WeakSINDy", "SINDy-PI", "SR3",
                "E-SINDy", "ARGOS", "NODE+d"]
# additions: library parity, derivative augmentation,
# and the strong-form Bayesian ablation
# NOTE: every parity task passes opts=None, so only methods that need
# no options belong here.  The single-scale variant (WFS-L1) lives in
# run_ablation.py, which supplies {"L": 1} explicitly; putting it here
# would silently run it at the default L=3.
PARITY_METHODS = ["SINDy-poly", "WeakSINDy-poly", "SINDy-par",
                  "WeakSINDy-par", "LASSO+deriv", "WeakSINDy+deriv",
                  "BayesSINDy"]

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    tasks = []
    for s in ALL_SYSTEMS:
        for sig in NOISE_LEVELS:
            for seed in SEEDS:
                if which in ("all", "main"):
                    for m in MAIN_METHODS:
                        tasks.append((s.name, m, sig, seed, None))
                if which in ("all", "parity"):
                    for m in PARITY_METHODS:
                        tasks.append((s.name, m, sig, seed, None))
    print(f"{len(tasks)} cells")
    run_grid(tasks, "main_grid.jsonl" if which != "parity"
             else "parity_grid.jsonl")
