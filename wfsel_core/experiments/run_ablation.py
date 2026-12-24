"""Component ablation across ALL FOUR noise levels: GLS,
multi-scale, bootstrap, EBIC, VI fast path, derivative library."""

from common import ALL_SYSTEMS, NOISE_LEVELS, SEEDS, ABLATIONS, run_grid

if __name__ == "__main__":
    tasks = []
    for s in ALL_SYSTEMS:
        for sig in NOISE_LEVELS:
            for seed in SEEDS:
                for name, opts in ABLATIONS.items():
                    if name == "WFS-noDeriv" and \
                            not s.lib.get("deriv", False):
                        continue
                    tasks.append((s.name, name if name != "WFS"
                                  else "WFS", sig, seed, dict(opts)))
    print(f"{len(tasks)} cells")
    run_grid(tasks, "ablation_grid.jsonl")
