"""Support-F1, coefficient error, and design-conditioning metrics."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def support_f1(pred_names: List[str], truth: Dict[str, float]) -> float:
    pred = set(pred_names)
    true = set(truth.keys())
    if not pred and not true:
        return 1.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(true)
    return 2 * p * r / (p + r)


def coefficient_error(pred: Dict[str, float], truth: Dict[str, float]) -> float:
    """Relative l2 coefficient error RESTRICTED TO THE TRUE SUPPORT,

        || xi_hat_{S*} - xi*_{S*} ||_2 / || xi*_{S*} ||_2 ,

    the relative error on the true support.
    A true term the estimator missed contributes its full magnitude."""
    keys = sorted(truth)
    pv = np.array([pred.get(k, 0.0) for k in keys])
    tv = np.array([truth[k] for k in keys])
    return float(np.linalg.norm(pv - tv) / max(np.linalg.norm(tv), 1e-12))


def eval_equation(names: List[str], support: np.ndarray, coef: np.ndarray,
                  truth: Dict[str, float]) -> Dict[str, float]:
    pred_names = [n for n, s in zip(names, support) if s]
    pred = {n: float(c) for n, c, s in zip(names, coef, support) if s}
    return dict(
        f1=support_f1(pred_names, truth),
        coef_err=coefficient_error(pred, truth),
        n_pred=len(pred_names),
        n_true=len(truth),
        exact=float(set(pred_names) == set(truth.keys())),
    )


def interval_coverage(names: List[str], lo: np.ndarray, hi: np.ndarray,
                      truth: Dict[str, float]) -> Dict[str, float]:
    """Coverage of TRUE-support coefficients by [lo, hi] (a missed term
    has a degenerate interval [0, 0] and never covers a nonzero truth)."""
    hits, widths, sel_hits = [], [], []
    for j, n in enumerate(names):
        if n in truth:
            covered = float(lo[j] <= truth[n] <= hi[j])
            hits.append(covered)
            widths.append(float(hi[j] - lo[j]))
            if hi[j] - lo[j] > 1e-12:      # term was selected
                sel_hits.append(covered)
    return dict(coverage=float(np.mean(hits)) if hits else np.nan,
                width=float(np.mean(widths)) if widths else np.nan,
                cov_sel=float(np.mean(sel_hits)) if sel_hits else np.nan,
                n_sel=len(sel_hits))


def restricted_eigen(A: np.ndarray, names: List[str],
                     truth: Dict[str, float]) -> Dict[str, float]:
    """kappa = lambda_min of the column-normalised Gram on the true
    support, plus the full-design minimum eigenvalue and the mutual
    coherence."""
    An = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-300)
    G = An.T @ An
    idx = [j for j, n in enumerate(names) if n in truth]
    kap_S = float(np.linalg.eigvalsh(G[np.ix_(idx, idx)]).min()) if idx else np.nan
    kap_all = float(np.linalg.eigvalsh(G).min())
    off = np.abs(G - np.diag(np.diag(G)))
    return dict(kappa_S=kap_S, kappa_all=kap_all,
                coherence=float(off.max()))
