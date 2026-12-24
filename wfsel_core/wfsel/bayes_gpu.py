"""Batched collapsed Gibbs on the GPU.

The bootstrap-stability stage runs B independent replicate samplers on
row-resampled copies of the same (K x P) system.  All B replicates are
advanced simultaneously: one inclusion flip evaluates the collapsed
marginal for the whole batch with fixed (B, P, P) shapes.

Fixed-shape trick: the exact spike-and-slab marginal over a support S
equals the limit eps -> 0 of a Gaussian prior with per-coordinate
variance v_j = tau0^2 (included) or eps (excluded):

  log p(y | v) = -K/2 log(2 pi sigma^2) - 1/2 [ y'y/sigma^2 - r' M^-1 r ]
                 - 1/2 sum_j log v_j - 1/2 log |M|,
  M = Phi'Phi / sigma^2 + diag(1/v),  r = Phi'y / sigma^2.

For excluded j the log eps terms cancel between sum log v_j and log|M|
up to O(eps), so eps = 1e-12 tau0^2 in float64 reproduces the exact
restricted marginal to ~1e-9 -- verified against the CPU sampler.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:            # pragma: no cover
    _HAS_TORCH = False


def gpu_available() -> bool:
    return _HAS_TORCH and torch.cuda.is_available()


def _batched_logmarg(Gram, xty, yty, sigma2, z, tau02, eps):
    """log p(y | z) + const for a (B, P) batch of inclusion vectors."""
    B, P = z.shape
    v = torch.where(z, tau02, eps)                       # (B, P)
    M = Gram / sigma2[:, None, None] + torch.diag_embed(1.0 / v)
    L = torch.linalg.cholesky(M)
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    r = (xty / sigma2[:, None]).unsqueeze(-1)            # (B, P, 1)
    sol = torch.cholesky_solve(r, L)
    quad = yty / sigma2 - (r.squeeze(-1) * sol.squeeze(-1)).sum(-1)
    return -0.5 * (quad + torch.log(v).sum(-1) + logdet)


def batched_gibbs_supports(Phi_list, y_list, pi_0=0.1, tau_0=None,
                           n_iter=80, seed=0, device="cuda"):
    """Run B collapsed-Gibbs samplers (one per (Phi, y) pair) in
    lock-step on the GPU.  Returns (B, n_kept, P) bool sample array.
    """
    B = len(Phi_list)
    P = Phi_list[0].shape[1]
    dev = torch.device(device)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)

    Gram = torch.stack([torch.tensor(A.T @ A, dtype=torch.float64)
                        for A in Phi_list]).to(dev)
    xty = torch.stack([torch.tensor(A.T @ y, dtype=torch.float64)
                       for A, y in zip(Phi_list, y_list)]).to(dev)
    yty = torch.tensor([float(y @ y) for y in y_list],
                       dtype=torch.float64, device=dev)

    # per-replicate ridge residual variance and slab scale
    sig2 = []
    t0s = []
    for A, y in zip(Phi_list, y_list):
        ridge = np.linalg.solve(A.T @ A + 1e-6 * np.eye(P), A.T @ y)
        r = y - A @ ridge
        sig2.append(max(np.var(r), 1e-10 * max(np.var(y), 1e-300), 1e-300))
        t0s.append(tau_0 if tau_0 is not None
                   else max(1.0, float(np.linalg.norm(y))))
    sigma2 = torch.tensor(sig2, dtype=torch.float64, device=dev)
    tau02 = torch.tensor(np.array(t0s) ** 2, dtype=torch.float64,
                         device=dev)[:, None].expand(B, P).contiguous()
    eps = tau02 * 1e-12

    lp_in_prior = float(np.log(pi_0))
    lp_out_prior = float(np.log1p(-pi_0))

    z = (torch.rand((B, P), generator=g, device=dev) < pi_0)
    burn = n_iter // 2
    kept = torch.zeros((B, n_iter - burn, P), dtype=torch.bool, device=dev)
    cpu_rng = np.random.default_rng(seed)

    for it in range(n_iter):
        for j in cpu_rng.permutation(P):
            z_in = z.clone()
            z_in[:, j] = True
            z_out = z.clone()
            z_out[:, j] = False
            lp_in = _batched_logmarg(Gram, xty, yty, sigma2, z_in,
                                     tau02, eps) + lp_in_prior
            lp_out = _batched_logmarg(Gram, xty, yty, sigma2, z_out,
                                      tau02, eps) + lp_out_prior
            m = torch.maximum(lp_in, lp_out)
            p_in = torch.exp(lp_in - m)
            p = p_in / (p_in + torch.exp(lp_out - m))
            z[:, j] = torch.rand(B, generator=g, device=dev) < p
        if it >= burn:
            kept[:, it - burn] = z
    return kept.cpu().numpy()


def bootstrap_stability_gpu(Phi: np.ndarray, y: np.ndarray,
                            n_boot: int = 30, pi_0: float = 0.1,
                            tau_0=None, min_freq: float = 0.1,
                            gamma: float = 1.0, seed: int = 0) -> np.ndarray:
    """GPU-batched version of refine.bootstrap_stability."""
    from .refine import bic_refine

    rng = np.random.default_rng(seed)
    K, P = Phi.shape
    Phis, ys = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, K, size=K)
        Phis.append(Phi[idx])
        ys.append(y[idx])
    kept = batched_gibbs_supports(Phis, ys, pi_0=pi_0, tau_0=tau_0,
                                  n_iter=80, seed=seed)
    incl = np.zeros(P)
    for b in range(n_boot):
        S, _ = bic_refine(kept[b][None], Phis[b], ys[b],
                          min_freq=min_freq, gamma=gamma)
        incl += S
    return incl / n_boot
