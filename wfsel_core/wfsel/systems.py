"""The 17-system ODE benchmark and its grouping.

Groups (sizes in parentheses)
------------------------------------------
second_order (3)  spring-mass damper, simple pendulum, pendulum with drag
                  -- only x(t) is observed; the target is x''
canonical (4)     linear damped osc., cubic damped osc., Lorenz, Hopf
extra_first (8)   van der Pol, FitzHugh-Nagumo, Lotka-Volterra,
                  Hindmarsh-Rose, Sel'kov, Brusselator, Morris-Lecar,
                  Roessler
stiff_driven (2)  Oregonator (Field-Noyes), driven Duffing

Deployed libraries per group:
  second_order : poly(x, p=4) + {sin x, cos x}       + {x'}
  canonical    : poly(x, p=5)
  extra_first  : poly(x, p=3) + {sin x, cos x, e^-x}
  stiff_driven : poly(x, p=3) + {sin wt, cos wt}     + {x'}

Integration: RK45 at rtol=1e-10, atol=1e-12 (LSODA/BDF for the stiff
Oregonator).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np
from scipy.integrate import solve_ivp

LIB_SECOND = dict(poly_deg=4, trig_x=True, exp_negx=False,
                  forcing=False, deriv=True)
LIB_CANON = dict(poly_deg=5, trig_x=False, exp_negx=False,
                 forcing=False, deriv=False)
LIB_FIRST = dict(poly_deg=3, trig_x=True, exp_negx=True,
                 forcing=False, deriv=False)
LIB_STIFF = dict(poly_deg=3, trig_x=False, exp_negx=False,
                 forcing=True, deriv=True)
# conservation-law form d/dt[m(x) x'] = F(x): needs the second-order
# total-derivative atoms d2/dt2 G(x), which are nonlinear in x'
LIB_CONS = dict(poly_deg=3, trig_x=True, exp_negx=False, forcing=False,
                deriv=True, deriv_poly=True, totdev2=True,
                totdev2_powers=(1, 2))


@dataclass
class System:
    name: str
    group: str
    dim: int
    rhs: Callable
    x0: np.ndarray
    T: float
    dt: float
    second_order: bool
    truth: List[Dict[str, float]]
    lib: Dict = field(default_factory=dict)
    x0_jitter: float = 0.05
    omega: float = 1.0
    stiff: bool = False


def _t_grid(sys: "System"):
    return np.linspace(0.0, sys.T, int(round(sys.T / sys.dt)) + 1)


def simulate(sys: System, seed: int = 0) -> Dict[str, np.ndarray]:
    """Integrate; second-order systems expose only the position channel."""
    rng = np.random.default_rng(seed)
    x0 = sys.x0 * (1.0 + sys.x0_jitter * rng.standard_normal(sys.x0.shape))
    t = _t_grid(sys)
    method = "LSODA" if sys.stiff else "RK45"
    sol = solve_ivp(sys.rhs, (t[0], t[-1]), x0, t_eval=t,
                    rtol=1e-10, atol=1e-12, method=method)
    if not sol.success or sol.y.shape[1] != t.size:
        sol = solve_ivp(sys.rhs, (t[0], t[-1]), x0, t_eval=t,
                        rtol=1e-9, atol=1e-11, method="BDF")
    if not sol.success or sol.y.shape[1] != t.size:
        raise RuntimeError(
            f"integration of {sys.name} failed ({sol.y.shape[1]}/{t.size} "
            f"points): the vector field is likely singular on this "
            f"trajectory")
    X = sol.y.T
    if sys.second_order:
        X = X[:, :1]
    return {"t": t, "X": X}


def add_noise(X: np.ndarray, sigma_rel: float, seed: int) -> np.ndarray:
    """Additive iid Gaussian state noise, std = sigma_rel * channel std."""
    if sigma_rel <= 0:
        return X.copy()
    rng = np.random.default_rng(10_000 + seed)
    return X + sigma_rel * X.std(axis=0, keepdims=True) \
        * rng.standard_normal(X.shape)


# ==================================================================
# Second-order mechanical (3): observe x only, identify x''
# ==================================================================

def _spring_mass_damper():
    def rhs(t, s):
        x, v = s
        return [v, -4.0 * x - 0.4 * v]
    return System("spring_mass_damper", "second_order", 2, rhs,
                  np.array([2.0, 0.0]), T=20.0, dt=0.01, second_order=True,
                  truth=[{"x": -4.0, "x'": -0.4}], lib=dict(LIB_SECOND))


def _simple_pendulum():
    def rhs(t, s):
        x, v = s
        return [v, -4.0 * np.sin(x)]
    return System("simple_pendulum", "second_order", 2, rhs,
                  np.array([1.0, 0.0]), T=20.0, dt=0.01, second_order=True,
                  truth=[{"sin(x)": -4.0}], lib=dict(LIB_SECOND))


def _pendulum_drag():
    def rhs(t, s):
        x, v = s
        return [v, -4.0 * np.sin(x) - 0.3 * v]
    return System("pendulum_drag", "second_order", 2, rhs,
                  np.array([1.5, 0.0]), T=20.0, dt=0.01, second_order=True,
                  truth=[{"sin(x)": -4.0, "x'": -0.3}], lib=dict(LIB_SECOND))


# ==================================================================
# SINDy canonical (4)
# ==================================================================

def _linear_osc():
    def rhs(t, s):
        x, y = s
        return [-0.1 * x + 2.0 * y, -2.0 * x - 0.1 * y]
    return System("linear_damped_osc", "canonical", 2, rhs,
                  np.array([2.0, 0.0]), T=25.0, dt=0.01, second_order=False,
                  truth=[{"x": -0.1, "y": 2.0}, {"x": -2.0, "y": -0.1}],
                  lib=dict(LIB_CANON))


def _cubic_osc():
    def rhs(t, s):
        x, y = s
        return [-0.1 * x ** 3 + 2.0 * y ** 3, -2.0 * x ** 3 - 0.1 * y ** 3]
    return System("cubic_damped_osc", "canonical", 2, rhs,
                  np.array([1.0, 0.0]), T=25.0, dt=0.01, second_order=False,
                  truth=[{"x^3": -0.1, "y^3": 2.0},
                         {"x^3": -2.0, "y^3": -0.1}],
                  lib=dict(LIB_CANON))


def _lorenz():
    def rhs(t, s):
        x, y, z = s
        return [10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z]
    return System("lorenz", "canonical", 3, rhs,
                  np.array([-8.0, 7.0, 27.0]), T=10.0, dt=0.002,
                  second_order=False,
                  truth=[{"x": -10.0, "y": 10.0},
                         {"x": 28.0, "y": -1.0, "x z": -1.0},
                         {"z": -8.0 / 3.0, "x y": 1.0}],
                  lib=dict(LIB_CANON))


def _hopf():
    """Hopf normal form at mu = 0.3."""
    def rhs(t, s):
        x, y = s
        r2 = x * x + y * y
        return [0.3 * x - y - x * r2, x + 0.3 * y - y * r2]
    return System("hopf", "canonical", 2, rhs, np.array([0.1, 0.0]),
                  T=25.0, dt=0.01, second_order=False,
                  truth=[{"x": 0.3, "y": -1.0, "x^3": -1.0, "x y^2": -1.0},
                         {"x": 1.0, "y": 0.3, "x^2 y": -1.0, "y^3": -1.0}],
                  lib=dict(LIB_CANON))


# ==================================================================
# Additional first-order (8)
# ==================================================================

def _van_der_pol():
    def rhs(t, s):
        x, y = s
        return [y, 2.0 * (1 - x ** 2) * y - x]
    return System("van_der_pol", "extra_first", 2, rhs,
                  np.array([2.0, 0.0]), T=25.0, dt=0.005, second_order=False,
                  truth=[{"y": 1.0},
                         {"x": -1.0, "y": 2.0, "x^2 y": -2.0}],
                  lib=dict(LIB_FIRST))


def _fitzhugh_nagumo():
    def rhs(t, s):
        v, w = s
        return [v - v ** 3 / 3.0 - w + 0.5,
                0.08 * (v + 0.7 - 0.8 * w)]
    return System("fitzhugh_nagumo", "extra_first", 2, rhs,
                  np.array([-1.0, 0.5]), T=100.0, dt=0.02,
                  second_order=False,
                  truth=[{"1": 0.5, "x": 1.0, "x^3": -1.0 / 3.0, "y": -1.0},
                         {"1": 0.08 * 0.7, "x": 0.08, "y": -0.08 * 0.8}],
                  lib=dict(LIB_FIRST))


def _lotka_volterra():
    def rhs(t, s):
        x, y = s
        return [1.0 * x - 0.1 * x * y, -1.5 * y + 0.075 * x * y]
    return System("lotka_volterra", "extra_first", 2, rhs,
                  np.array([10.0, 5.0]), T=20.0, dt=0.005,
                  second_order=False,
                  truth=[{"x": 1.0, "x y": -0.1},
                         {"y": -1.5, "x y": 0.075}],
                  lib=dict(LIB_FIRST))


def _hindmarsh_rose():
    """Standard (polynomial) Hindmarsh-Rose bursting neuron."""
    a, b, c, dd, r, s_, xr, I = 1.0, 3.0, 1.0, 5.0, 0.006, 4.0, -1.6, 2.0

    def rhs(t, st):
        x, y, z = st
        return [y - a * x ** 3 + b * x ** 2 - z + I,
                c - dd * x ** 2 - y,
                r * (s_ * (x - xr) - z)]
    return System("hindmarsh_rose", "extra_first", 3, rhs,
                  np.array([-1.0, -5.0, 2.0]), T=200.0, dt=0.05,
                  second_order=False,
                  truth=[{"y": 1.0, "x^3": -a, "x^2": b, "z": -1.0, "1": I},
                         {"1": c, "x^2": -dd, "y": -1.0},
                         {"1": -r * s_ * xr, "x": r * s_, "z": -r}],
                  lib=dict(LIB_FIRST))


def _selkov():
    def rhs(t, s):
        x, y = s
        return [-x + 0.08 * y + x * x * y,
                0.6 - 0.08 * y - x * x * y]
    return System("selkov", "extra_first", 2, rhs, np.array([0.7, 1.25]),
                  T=60.0, dt=0.02, second_order=False,
                  truth=[{"x": -1.0, "y": 0.08, "x^2 y": 1.0},
                         {"1": 0.6, "y": -0.08, "x^2 y": -1.0}],
                  lib=dict(LIB_FIRST))


def _brusselator():
    def rhs(t, s):
        x, y = s
        return [1.0 + x * x * y - 4.0 * x, 3.0 * x - x * x * y]
    return System("brusselator", "extra_first", 2, rhs,
                  np.array([1.0, 3.0]), T=30.0, dt=0.005,
                  second_order=False,
                  truth=[{"1": 1.0, "x^2 y": 1.0, "x": -4.0},
                         {"x": 3.0, "x^2 y": -1.0}],
                  lib=dict(LIB_FIRST))


def _morris_lecar():
    """Cubic-gated Morris-Lecar reduction.

    The full Morris-Lecar gating functions are tanh-based and hence not
    representable in the deployed polynomial/trig/exp library; we use
    the standard cubic reduction of the fast gating variable so that the
    ground-truth support is well defined."""
    def rhs(t, s):
        v, w = s
        return [0.6 * v - 0.5 * v ** 3 - w + 0.15,
                0.05 * (1.2 * v - w)]
    return System("morris_lecar", "extra_first", 2, rhs,
                  np.array([-0.3, 0.0]), T=120.0, dt=0.02,
                  second_order=False,
                  truth=[{"1": 0.15, "x": 0.6, "x^3": -0.5, "y": -1.0},
                         {"x": 0.06, "y": -0.05}],
                  lib=dict(LIB_FIRST))


def _roessler():
    def rhs(t, s):
        x, y, z = s
        return [-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)]
    return System("roessler", "extra_first", 3, rhs,
                  np.array([1.0, 1.0, 1.0]), T=25.0, dt=0.005,
                  second_order=False,
                  truth=[{"y": -1.0, "z": -1.0},
                         {"x": 1.0, "y": 0.2},
                         {"1": 0.2, "z": -5.7, "x z": 1.0}],
                  lib=dict(LIB_FIRST))


# ==================================================================
# Stiff / driven (2)
# ==================================================================

def _oregonator():
    """Three-variable Field-Noyes Oregonator (scaled, stiff)."""
    q, f, eps, epsp = 8.375e-6, 1.0, 9.9e-3, 1.98e-5

    def rhs(t, s):
        x, y, z = s
        return [(q * y - x * y + x * (1.0 - x)) / eps,
                (-q * y - x * y + f * z) / epsp,
                x - z]
    return System("oregonator", "stiff_driven", 3, rhs,
                  np.array([0.4, 1.0e-3, 0.6]), T=6.0, dt=0.002,
                  second_order=False, stiff=True,
                  truth=[{"y": q / eps, "x y": -1.0 / eps,
                          "x": 1.0 / eps, "x^2": -1.0 / eps},
                         {"y": -q / epsp, "x y": -1.0 / epsp,
                          "z": f / epsp},
                         {"x": 1.0, "z": -1.0}],
                  lib=dict(LIB_STIFF), x0_jitter=0.02)


def _driven_duffing():
    """x'' + c x' + x + x^3 = gamma cos(omega t); observe x only."""
    c, gamma, om = 0.3, 0.5, 1.2

    def rhs(t, s):
        x, v = s
        return [v, -c * v - x - x ** 3 + gamma * np.cos(om * t)]
    return System("driven_duffing", "stiff_driven", 2, rhs,
                  np.array([0.5, 0.0]), T=40.0, dt=0.01, second_order=True,
                  truth=[{"x'": -c, "x": -1.0, "x^3": -1.0,
                          "cos(wt)": gamma}],
                  lib=dict(LIB_STIFF), omega=om)


# ==================================================================
# Conservation-law form (3): d/dt[m(x) x'] = F(x), observe x only.
# Expanding gives m(x) x'' + m'(x) x'^2 = F(x), which is NONLINEAR in
# x' and therefore outside every state-only library and outside the
# k=1 linear-in-derivative class.  In the total-derivative basis it is
# exactly sparse:  d2/dt2 G(x) - F(x) = 0  with G' = m.
# ==================================================================

def _var_inertia_cubic():
    """d/dt[(1 + a x^2) x'] = -k x   ->   D2[x + a x^3/3] + k x = 0."""
    a, k = 0.6, 4.0

    def rhs(t, s):
        x, v = s
        return [v, -(k * x + 2 * a * x * v * v) / (1.0 + a * x * x)]
    return System("var_inertia_cubic", "conservation", 2, rhs,
                  np.array([1.5, 0.0]), T=20.0, dt=0.01, second_order=True,
                  truth=[{"D2[x^3/3]": -a, "x": -k}], lib=dict(LIB_CONS))


def _var_mass_linear():
    """d/dt[(1 + b x) x'] = -k x - c x'  (variable mass with damping).

    b and x0 are chosen so that the mass m(x) = 1 + b x stays bounded
    away from zero over the whole trajectory (|b x| <= 0.3); otherwise
    the ODE is singular and the integration is not defined."""
    b, k, c = 0.3, 3.0, 0.25

    def rhs(t, s):
        x, v = s
        return [v, (-k * x - c * v - b * v * v) / (1.0 + b * x)]
    return System("var_mass_linear", "conservation", 2, rhs,
                  np.array([0.9, 0.0]), T=20.0, dt=0.01, second_order=True,
                  truth=[{"D2[x^2/2]": -b, "x": -k, "x'": -c}],
                  lib=dict(LIB_CONS))


def _swinging_pendulum():
    """Pendulum with configuration-dependent inertia (mass on a moving
    radius): d/dt[(1 + a x^2) x'] = -w2 sin(x)."""
    a, w2 = 0.4, 4.0

    def rhs(t, s):
        x, v = s
        return [v, (-w2 * np.sin(x) - 2 * a * x * v * v) / (1.0 + a * x * x)]
    return System("inertia_pendulum", "conservation", 2, rhs,
                  np.array([1.0, 0.0]), T=25.0, dt=0.01, second_order=True,
                  truth=[{"D2[x^3/3]": -a, "sin(x)": -w2}],
                  lib=dict(LIB_CONS))


ALL_SYSTEMS = [
    _spring_mass_damper(), _simple_pendulum(), _pendulum_drag(),
    _linear_osc(), _cubic_osc(), _lorenz(), _hopf(),
    _van_der_pol(), _fitzhugh_nagumo(), _lotka_volterra(),
    _hindmarsh_rose(), _selkov(), _brusselator(), _morris_lecar(),
    _roessler(),
    _oregonator(), _driven_duffing(),
    _var_inertia_cubic(), _var_mass_linear(), _swinging_pendulum(),
]

SYSTEMS_BY_NAME = {s.name: s for s in ALL_SYSTEMS}
GROUP_ORDER = ["second_order", "canonical", "extra_first", "stiff_driven",
               "conservation"]
GROUP_LABEL = {"second_order": "Second-order (3)",
               "canonical": "SINDy canonical (4)",
               "extra_first": "Extra first-order (8)",
               "stiff_driven": "Forced / non-aut. (2)",
               "conservation": "Conservation-law (3)"}

assert len(ALL_SYSTEMS) == 20
_counts = {g: sum(1 for s in ALL_SYSTEMS if s.group == g) for g in GROUP_ORDER}
assert _counts == {"second_order": 3, "canonical": 4, "extra_first": 8,
                   "stiff_driven": 2, "conservation": 3}, _counts


def quad_drag():
    """Misspecification probe: quadratic drag, outside the k=1 class."""
    def rhs(t, s):
        x, v = s
        return [v, -4.0 * x - 0.8 * v * np.abs(v)]
    return System("quad_drag", "misspecified", 2, rhs,
                  np.array([1.5, 0.0]), T=25.0, dt=0.01, second_order=True,
                  truth=[{"x": -4.0}], lib=dict(LIB_SECOND))
