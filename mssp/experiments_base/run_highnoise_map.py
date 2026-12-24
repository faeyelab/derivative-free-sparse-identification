"""the MAP + pruning variant on the high-noise subset (sigma 0.1, 0.2, 0.5).

Decides whether EBIC + bootstrap earn their cost anywhere: the main grid shows no
mean-F1 benefit up to sigma = 5e-2."""
import json, os, time
import _paths  # noqa: F401
from common import run_cell, SEEDS
from run_highnoise import SUBSET, HIGH_SIGMAS

out = os.path.join(_paths.OUT, "highnoise_map.jsonl")
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); done.add((r["system"], r["sigma"], r["seed"]))
t0 = time.time()
with open(out, "a") as f:
    for name in SUBSET:
        for sig in HIGH_SIGMAS:
            for seed in SEEDS:
                if (name, sig, seed) in done:
                    continue
                for row in run_cell((name, "WFS-MAP", sig, seed,
                                     {"ebic_refine": False, "bootstrap": False})):
                    f.write(json.dumps(row) + "\n")
                f.flush()
print("done in %.0fs" % (time.time() - t0))
