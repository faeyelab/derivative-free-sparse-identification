"""Exact posterior-mode search for the collapsed spike-and-slab model by branch and bound.

Objective (negative log posterior up to a constant, unit-norm columns):
    J(S) = 1/2 quad(S) + 1/2 [logdet(G_S + lam I) - |S| log lam] + |S| c_pi,
    quad(S) = (y'y - x_S'(G_S + lam I)^{-1} x_S) / sigma2,  lam = sigma2 / tau0^2,
    c_pi = log((1 - pi0) / pi0).
quad is non-increasing and the log-determinant non-decreasing when S grows, so
    LB(F, U) = 1/2 quad(F u U) + 1/2 [logdet(G_F + lam I) - |F| log lam] + |F| c_pi
bounds J(S) from below for every F <= S <= F u U.

Search space S(k, kappa0) = {S : |S| <= k, lambda_min(G_S) >= kappa0} (G has unit
diagonal). lambda_min is non-increasing in S, so an infeasible F prunes its subtree.

Returns the exact m best supports in the search space, the number of nodes, and a
certified lower bound on J over the unexplored part when a node limit stops the search
(gap = 0 when the search finishes)."""
from __future__ import annotations

import heapq
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class Objective:
    def __init__(self, A, y, sigma2, tau02, pi0):
        self.G = A.T @ A
        self.xty = A.T @ y
        self.yty = float(y @ y)
        self.s2 = float(sigma2)
        self.lam = float(sigma2) / float(tau02)
        self.cpi = float(np.log((1.0 - pi0) / pi0))
        self.P = A.shape[1]

    def quad(self, idx):
        if len(idx) == 0:
            return self.yty / self.s2
        idx = np.asarray(idx)
        Gs = self.G[np.ix_(idx, idx)] + self.lam * np.eye(idx.size)
        try:
            c = cho_factor(Gs, check_finite=False)
        except np.linalg.LinAlgError:
            return 0.0  # never prunes wrongly: quad >= 0
        xs = self.xty[idx]
        return max(self.yty - float(xs @ cho_solve(c, xs, check_finite=False)), 0.0) / self.s2

    def logdet(self, idx):
        if len(idx) == 0:
            return 0.0
        idx = np.asarray(idx)
        Gs = self.G[np.ix_(idx, idx)] + self.lam * np.eye(idx.size)
        sign, ld = np.linalg.slogdet(Gs)
        return float(ld) - idx.size * np.log(self.lam)

    def J(self, idx):
        return 0.5 * self.quad(idx) + 0.5 * self.logdet(idx) + len(idx) * self.cpi

    def lb(self, F, U):
        return 0.5 * self.quad(list(F) + list(U)) + 0.5 * self.logdet(F) + len(F) * self.cpi


def lam_min(G, idx):
    if len(idx) <= 1:
        return 1.0 if len(idx) == 1 else np.inf
    return float(np.linalg.eigvalsh(G[np.ix_(idx, idx)])[0])


def bnb(obj: Objective, k: int, kappa0: float = 0.0, m: int = 5,
        order=None, incumbents=(), max_nodes: int = 2_000_000, time_limit: float = 600.0,
        cutoff: float = np.inf, feasible=None):
    """Depth-first branch and bound (include-first). `incumbents` are supports to seed the
    top-m list (they are re-evaluated and kept only if feasible). `cutoff` prunes every
    node whose bound is >= cutoff (decision version: is there a support with J < cutoff?).
    `feasible(list)` replaces the kappa0 test when given (must be inherited by subsets)."""
    if feasible is None:
        feasible = (lambda idx: kappa0 <= 0 or lam_min(obj.G, idx) >= kappa0)
    P = obj.P
    order = list(range(P)) if order is None else list(order)
    best = []  # max-heap via (-J, tuple)
    seen = set()

    def offer(S):
        key = tuple(sorted(S))
        if key in seen:
            return
        if len(key) > k or not feasible(list(key)):
            return
        val = obj.J(list(key))
        seen.add(key)
        if len(best) < m:
            heapq.heappush(best, (-val, key))
        elif val < -best[0][0]:
            heapq.heapreplace(best, (-val, key))

    offer(())
    for S in incumbents:
        offer(list(S))

    def thresh():
        return min(cutoff, -best[0][0] if len(best) >= m else np.inf)

    t0 = time.perf_counter()
    nodes = 0
    stack = [((), 0)]   # (F tuple, position in order)
    open_lb = np.inf
    stopped = False
    while stack:
        F, i = stack.pop()
        nodes += 1
        if nodes > max_nodes or (time.perf_counter() - t0) > time_limit:
            # certified bound over everything not yet explored
            stopped = True
            rest = [(F, i)] + stack
            open_lb = min(obj.lb(list(f), order[j:]) for f, j in rest)
            break
        U = order[i:]
        if len(F) >= k or not U:
            offer(list(F))
            continue
        bound = obj.lb(list(F), U)
        if bound >= thresh():
            continue
        offer(list(F))   # F itself is a candidate (all of U excluded)
        j = U[0]
        # exclude-branch pushed first so the include-branch is explored first
        stack.append((F, i + 1))
        Fn = F + (j,)
        if feasible(list(Fn)):
            stack.append((Fn, i + 1))
    top = sorted([(-v, s) for v, s in best])
    gap = 0.0 if not stopped else max(top[0][0] - open_lb, 0.0)
    return dict(top=[(float(v), list(s)) for v, s in top], nodes=nodes,
                time=time.perf_counter() - t0, finished=not stopped,
                open_lb=float(open_lb), gap=float(gap))


def default_order(A, y, lam=1e-6):
    """Order variables by |t|-like score of a ridge fit (strong first)."""
    P = A.shape[1]
    G = A.T @ A + lam * np.eye(P)
    beta = np.linalg.solve(G, A.T @ y)
    r = y - A @ beta
    s2 = max(float(r @ r) / max(A.shape[0] - P, 1), 1e-300)
    se = np.sqrt(np.maximum(np.diag(np.linalg.inv(G)) * s2, 1e-300))
    return list(np.argsort(-np.abs(beta) / se))
