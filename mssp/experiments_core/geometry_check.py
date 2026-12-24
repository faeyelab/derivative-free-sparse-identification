"""Symbolic checks for Theorem 1 (which second-order systems admit order-two relations
in the derivative-free class D).

For a system  q'' = -Gamma(q)[q', q'] + C(q) q' + e(q)  the order-two D-relations that hold
on every solution correspond to functions G with  d^2G/dq_j dq_k = Gamma^i_jk dG/dq_i
(a parallel differential) whose damping form (C^T grad G) . dq is closed.  Their number is
the dimension of the space of parallel covector fields, i.e. the common kernel of the
curvature endomorphisms and their covariant derivatives (Ambrose-Singer, analytic case).

For each mechanical system we compute: Christoffel symbols of the kinetic metric
(Lagrangian systems) or of the momentum form, the Riemann tensor, the dimension of the
parallel-covector space at a generic point, and we verify explicit affine functions.
Output: results_core/geometry_check.txt (and json)."""
import json, os
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results_core")


def christoffel_from_metric(g, q):
    d = len(q)
    gi = sp.simplify(g.inv())
    Gam = [[[0] * d for _ in range(d)] for _ in range(d)]
    for i in range(d):
        for j in range(d):
            for k in range(d):
                Gam[i][j][k] = sp.simplify(sum(
                    gi[i, l] * (sp.diff(g[l, j], q[k]) + sp.diff(g[l, k], q[j])
                                - sp.diff(g[j, k], q[l])) / 2 for l in range(d)))
    return Gam


def christoffel_momentum_form(Mm, q):
    """d/dt[M(q) q'] = F  ->  q'' = -Gamma[q',q'] + M^{-1}F with
    Gamma^i_jk = (M^{-1})_il sym_jk dM_lj/dq_k."""
    d = len(q)
    Mi = sp.simplify(Mm.inv())
    Gam = [[[0] * d for _ in range(d)] for _ in range(d)]
    for i in range(d):
        for j in range(d):
            for k in range(d):
                Gam[i][j][k] = sp.simplify(sum(
                    Mi[i, l] * (sp.diff(Mm[l, j], q[k]) + sp.diff(Mm[l, k], q[j])) / 2
                    for l in range(d)))
    return Gam


def riemann(Gam, q):
    """R^i_{jkl} = d_k Gam^i_lj - d_l Gam^i_kj + Gam^i_km Gam^m_lj - Gam^i_lm Gam^m_kj."""
    d = len(q)
    R = {}
    for i in range(d):
        for j in range(d):
            for k in range(d):
                for l in range(d):
                    v = (sp.diff(Gam[i][l][j], q[k]) - sp.diff(Gam[i][k][j], q[l])
                         + sum(Gam[i][k][m] * Gam[m][l][j] - Gam[i][l][m] * Gam[m][k][j]
                               for m in range(d)))
                    R[(i, j, k, l)] = sp.simplify(v)
    return R


def cov_deriv_R(R, Gam, q):
    """(nabla_m R)^i_{jkl}."""
    d = len(q)
    out = {}
    for i in range(d):
        for j in range(d):
            for k in range(d):
                for l in range(d):
                    for m in range(d):
                        v = sp.diff(R[(i, j, k, l)], q[m])
                        v += sum(Gam[i][m][p] * R[(p, j, k, l)] for p in range(d))
                        v -= sum(Gam[p][m][j] * R[(i, p, k, l)] for p in range(d))
                        v -= sum(Gam[p][m][k] * R[(i, j, p, l)] for p in range(d))
                        v -= sum(Gam[p][m][l] * R[(i, j, k, p)] for p in range(d))
                        out[(i, j, k, l, m)] = v
    return out


def parallel_covector_dim(R, dR, q, point):
    """Dimension of the common kernel of phi -> (R^i_{jkl} phi_i)_{jkl} and of the same
    for nabla R, at a numeric point (rational, exact)."""
    d = len(q)
    sub = dict(zip(q, point))
    params = sorted({z for v in R.values() for z in sp.sympify(v).free_symbols} - set(q),
                    key=str)
    vals = [sp.Rational(7, 5), sp.Rational(3, 4), sp.Rational(9, 7), sp.Rational(5, 6),
            sp.Rational(11, 10), sp.Rational(4, 9), sp.Rational(13, 8)]
    sub.update({p_: vals[i % len(vals)] for i, p_ in enumerate(params)})
    rows = []
    for j in range(d):
        for k in range(d):
            for l in range(d):
                rows.append([R[(i, j, k, l)].subs(sub) for i in range(d)])
                for m in range(d):
                    rows.append([dR[(i, j, k, l, m)].subs(sub) for i in range(d)])
    import numpy as np
    Mn = np.array(sp.Matrix(rows).evalf(30).tolist(), dtype=float)
    sv = np.linalg.svd(Mn, compute_uv=False) if Mn.size else np.zeros(0)
    rank = int((sv > 1e-9 * max(1.0, sv.max() if sv.size else 1.0)).sum())
    return d - rank


def hess_gamma(G, Gam, q):
    d = len(q)
    return sp.Matrix(d, d, lambda j, k: sp.simplify(
        sp.diff(G, q[j], q[k]) - sum(Gam[i][j][k] * sp.diff(G, q[i]) for i in range(d))))


def report(name, Gam, q, point, affine=None, extra=None):
    R = riemann(Gam, q)
    nz = sorted({str(v) for v in R.values() if v != 0})
    dR = cov_deriv_R(R, Gam, q)
    dim = parallel_covector_dim(R, dR, q, point)
    rec = dict(system=name, d=len(q), flat=len(nz) == 0, n_relations=dim,
               curvature_sample=nz[:2])
    if affine:
        rec["affine_checks"] = {}
        for lab, G in affine.items():
            H = hess_gamma(G, Gam, q)
            rec["affine_checks"][lab] = bool(H == sp.zeros(len(q), len(q)))
    if extra:
        rec.update(extra)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    M, m, l, l1, l2, m1, m2, th, x, ph, r, al = sp.symbols(
        "M m l l1 l2 m1 m2 theta x phi r alpha", positive=True)

    # cart-pole, q = (x, theta), theta from vertical
    q = [x, th]
    g = sp.Matrix([[M + m, m * l * sp.cos(th)], [m * l * sp.cos(th), m * l ** 2]])
    Gam = christoffel_from_metric(g, q)
    w = sp.Function("w")(th)
    recs.append(report("cart-pole", Gam, q, [sp.Rational(1, 3), sp.Rational(2, 7)],
                       affine={"(M+m)x + m l sin(theta)": (M + m) * x + m * l * sp.sin(th)}))
    # second affine coordinate: w(theta) with w' = sqrt(m l^2 - m^2 l^2 cos^2/(M+m))
    hfun = sp.sqrt(m * l ** 2 - m ** 2 * l ** 2 * sp.cos(th) ** 2 / (M + m))
    Hw = sp.simplify(sp.diff(hfun, th) - Gam[1][1][1] * hfun)  # w'' - Gam^th_thth w'
    Hx = sp.simplify(-Gam[1][0][0] * hfun)                       # d2w/dx2 - Gam^th_xx w'
    Hxt = sp.simplify(-Gam[1][0][1] * hfun)
    recs[-1]["w_theta_affine"] = bool(Hw == 0 and Hx == 0 and Hxt == 0)

    # cart-pole with cart friction (Rayleigh dissipation c x'^2/2): C = -g^{-1} diag(c, 0).
    # A parallel dG gives a relation only if the damping form (C^T grad G) . dq is closed.
    cfr = sp.symbols("c_f", positive=True)
    Cd = -g.inv() * sp.diag(cfr, 0)
    closed = {}
    for lab, gradG in (("CoM (M+m)x + m l sin(theta)", sp.Matrix([M + m, m * l * sp.cos(th)])),
                       ("w(theta)", sp.Matrix([0, hfun]))):
        om = Cd.T * gradG
        curl = sp.simplify(sp.diff(om[0], th) - sp.diff(om[1], x))
        closed[lab] = bool(curl == 0)
    recs.append(dict(system="cart-pole with cart friction", d=2, flat=True,
                     n_relations=sum(closed.values()), damping_form_closed=closed))

    # double pendulum, q = (th1, th2)
    t1, t2 = sp.symbols("theta1 theta2")
    q = [t1, t2]
    g = sp.Matrix([[(m1 + m2) * l1 ** 2, m2 * l1 * l2 * sp.cos(t1 - t2)],
                   [m2 * l1 * l2 * sp.cos(t1 - t2), m2 * l2 ** 2]])
    Gam = christoffel_from_metric(g, q)
    recs.append(report("double pendulum", Gam, q, [sp.Rational(1, 3), sp.Rational(-2, 5)]))
    # numeric parameters to confirm nonzero curvature
    Rnum = riemann(christoffel_from_metric(g.subs({m1: 1, m2: 1, l1: 1, l2: 1}), q), q)
    recs[-1]["R_0101_unit_params"] = str(sp.simplify(Rnum[(0, 1, 0, 1)]))

    # two-link planar arm (no gravity) has the same metric family as the double pendulum
    # spherical pendulum, q = (theta, phi)
    q = [th, ph]
    g = sp.Matrix([[m * l ** 2, 0], [0, m * l ** 2 * sp.sin(th) ** 2]])
    Gam = christoffel_from_metric(g, q)
    recs.append(report("spherical pendulum", Gam, q, [sp.Rational(1, 3), sp.Rational(2, 7)]))

    # spherical pendulum on a cart, q = (x, theta, phi); bob at (x + l s_th c_ph, l s_th s_ph, -l c_th)
    q = [x, th, ph]
    pos = sp.Matrix([x + l * sp.sin(th) * sp.cos(ph), l * sp.sin(th) * sp.sin(ph), -l * sp.cos(th)])
    Jb = pos.jacobian(q)
    g = sp.simplify(sp.diag(M, 0, 0) + m * Jb.T * Jb)
    Gam = christoffel_from_metric(g, q)
    recs.append(report("spherical pendulum on cart", Gam, q,
                       [sp.Rational(1, 3), sp.Rational(2, 7), sp.Rational(3, 11)],
                       affine={"(M+m)x + m l sin(th)cos(ph)":
                               (M + m) * x + m * l * sp.sin(th) * sp.cos(ph)}))

    # point mass in the plane, polar coordinates
    q = [r, ph]
    g = sp.Matrix([[m, 0], [0, m * r ** 2]])
    Gam = christoffel_from_metric(g, q)
    recs.append(report("polar particle", Gam, q, [sp.Rational(3, 2), sp.Rational(2, 7)],
                       affine={"r cos(phi)": r * sp.cos(ph), "r sin(phi)": r * sp.sin(ph)}))

    # particle on a cone z = r cot(alpha)
    g = sp.Matrix([[m / sp.sin(al) ** 2, 0], [0, m * r ** 2]])
    Gam = christoffel_from_metric(g, q)
    recs.append(report("particle on a cone", Gam, q, [sp.Rational(3, 2), sp.Rational(2, 7)]))

    # scalar variable inertia (benchmark conservation-law group): any metric in 1D is flat
    # coupled momentum-form system of the benchmark: M = I + a Hess(x^2 y/2)
    a, y = sp.symbols("a y")
    q = [x, y]
    Mm = sp.Matrix([[1 + a * y, a * x], [a * x, 1]])
    Gam = christoffel_momentum_form(Mm, q)
    recs.append(report("coupled momentum form (benchmark)", Gam, q,
                       [sp.Rational(1, 3), sp.Rational(2, 7)],
                       affine={"x + a x y": x + a * x * y, "y + a x^2/2": y + a * x ** 2 / 2}))

    # diagonal mass matrix diag(1 + y^2, 1), Lagrangian
    g = sp.Matrix([[1 + y ** 2, 0], [0, 1]])
    Gam = christoffel_from_metric(g, q)
    recs.append(report("Lagrangian diag(1+y^2, 1)", Gam, q, [sp.Rational(1, 3), sp.Rational(2, 7)]))

    with open(os.path.join(OUT, "geometry_check.json"), "w") as f:
        json.dump(recs, f, indent=1, default=str)
    with open(os.path.join(OUT, "geometry_check.txt"), "w") as f:
        for r_ in recs:
            f.write(json.dumps(r_, default=str) + "\n")
    for r_ in recs:
        print(r_)


if __name__ == "__main__":
    main()
