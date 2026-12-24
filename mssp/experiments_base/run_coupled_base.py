"""Coupled-cart record under the primary (MAP + pruning) configuration."""
import json, os
import _paths  # noqa: F401
import run_apparatus as ra
from wfsel.model import fit_equation as _fe


def fe(A, b, S, seed=0, opts=None, **kw):
    o = dict(opts or {})
    o.update(ebic_refine=False, bootstrap=False)
    return _fe(A, b, S, seed=seed, opts=o, **kw)


ra.fit_equation = fe
r = ra.run_coupled()
json.dump(r, open(os.path.join(_paths.OUT, "coupled_base.json"), "w"), indent=1, default=str)
print({k: r[k] for k in ("model_modes_hz", "measured_modes_hz", "mode_err_pct")})
