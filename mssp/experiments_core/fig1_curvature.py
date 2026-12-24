"""Gaussian curvature of the kinetic-energy metric for Fig. 1 (Theorem 1's criterion).

Metrics with the parameters of mech_systems.py:
  cart-pole        g = [[M+m, m l cos th], [m l cos th, m l^2]]           (M, m, l) = (1, 0.3, 0.5)
  double pendulum  g = [[(m1+m2) l1^2, m2 l1 l2 cos D], [., m2 l2^2]],     D = th1 - th2,
                   (m1, m2, l1, l2) = (1, 0.8, 1, 0.9)
  spherical pendulum g = m l^2 diag(1, sin^2 th)                           (m, l) = (0.4, 0.6)
K = R_{0101} / det g with R_{ijkl} = g_{im} R^m_{jkl} (helpers of geometry_check.py); the sign is
fixed so that the sphere has K = +1/(m l^2), which is asserted.
Output: results_core/fig1_curvature.json (K on a grid of the angle, in 1/(kg m^2))"""
import json
import os

import numpy as np
import sympy as sp

from geometry_check import christoffel_from_metric, riemann, OUT


def gauss_curvature(g, q):
    Gam = christoffel_from_metric(g, q)
    R = riemann(Gam, q)
    R0101 = sum(g[0, m] * R[(m, 1, 0, 1)] for m in range(2))
    return sp.simplify(R0101 / g.det())


def main():
    x, th, t1, t2 = sp.symbols("x theta theta1 theta2", real=True)
    out = {}
    # spherical pendulum: sign check
    m, l = sp.Rational(2, 5), sp.Rational(3, 5)
    Ks = gauss_curvature(sp.Matrix([[m * l ** 2, 0], [0, m * l ** 2 * sp.sin(th) ** 2]]), [th, sp.Symbol("phi")])
    sgn = 1 if sp.simplify(Ks - 1 / (m * l ** 2)) == 0 else -1
    assert sp.simplify(sgn * Ks - 1 / (m * l ** 2)) == 0, Ks
    # cart-pole
    M, m, l = 1, sp.Rational(3, 10), sp.Rational(1, 2)
    Kc = sp.simplify(sgn * gauss_curvature(sp.Matrix([[M + m, m * l * sp.cos(th)],
                                                      [m * l * sp.cos(th), m * l ** 2]]), [x, th]))
    assert Kc == 0, Kc
    # double pendulum
    m1, m2, l1, l2 = 1, sp.Rational(4, 5), 1, sp.Rational(9, 10)
    gd = sp.Matrix([[(m1 + m2) * l1 ** 2, m2 * l1 * l2 * sp.cos(t1 - t2)],
                    [m2 * l1 * l2 * sp.cos(t1 - t2), m2 * l2 ** 2]])
    Kd = sp.simplify(sgn * gauss_curvature(gd, [t1, t2]))
    f = sp.lambdify(t1, Kd.subs(t2, 0), "numpy")
    grid = np.linspace(-np.pi, np.pi, 361)
    Kdv = np.asarray(f(grid), float) * np.ones_like(grid)
    out = dict(angle=grid.tolist(), K_cartpole=[0.0] * grid.size, K_spherical=float(sgn * Ks),
               K_double=Kdv.tolist(), K_double_expr=str(Kd), K_double_min=float(Kdv.min()),
               K_double_max=float(Kdv.max()))
    json.dump(out, open(os.path.join(OUT, "fig1_curvature.json"), "w"), indent=1)
    print("spherical", float(sgn * Ks), "double min/max", Kdv.min(), Kdv.max(), "\n", Kd)


if __name__ == "__main__":
    main()
