"""sampler diagnostics against exhaustive
enumeration (libraries with P <= 16). Adds f1_ebic_exact_pruned, the exact EBIC
minimiser followed by the same pruning as the posterior mode, so that the two
are compared on equal terms.

For each run we enumerate the exact collapsed log posterior of all 2^P supports
(the target the Gibbs sampler explores), and compare with what the deployed
sampler (300 sweeps x 2 chains) returns: whether its best visited support is the
exact mode, the exact posterior probability of each, the error of its inclusion
frequencies, between-chain agreement, and the F1 of the exact mode, of the
sampler's best support, and of the exact EBIC minimiser over all supports."""
import itertools, json, os, time
import numpy as np
from scipy.special import logsumexp
import _paths  # noqa: F401
from baselib import make_data, deployed_design
from wfsel.bayes import collapsed_gibbs, _Marginal
from wfsel.model import _column_normalize, _t_backward, _practical_filter
from wfsel.metrics import eval_equation
from wfsel.refine import ebic
from wfsel.systems import ALL_SYSTEMS

SIGMAS = [0.0, 1e-3, 1e-2, 5e-2]
SEEDS = [0, 1, 2, 3, 4]
PI0 = 0.1
SHARD = int(os.environ.get("BASE_SHARD", "0"))
NSHARD = int(os.environ.get("BASE_NSHARD", "1"))
OUT = os.path.join(_paths.OUT, f"enum_v2_s{SHARD}.jsonl")


def prune(An, b, S):
    if S.any():
        S = _t_backward(An, b, S, t_min=2.5)
    if S.any():
        S = _practical_filter(An, b, S, rel_tol=1e-4)
    return S


def run(sysd, sig, seed):
    _, t, X, _ = make_data(sysd.name, sig, seed)
    nq = 1 if sysd.second_order else X.shape[1]
    rows = []
    for e in range(nq):
        des = deployed_design(sysd, t, X, e, sig)
        A, b, names = des["A"], des["b"], des["names"]
        An, scale = _column_normalize(A)
        P = An.shape[1]
        t0 = time.perf_counter()
        zs, _, info = collapsed_gibbs(An, b, pi_0=PI0, n_iter=300, n_chains=2,
                                      seed=seed + 101 * e)
        t_gibbs = time.perf_counter() - t0
        marg = _Marginal(An, b, info["sigma2"], info["tau_0"] ** 2)
        t0 = time.perf_counter()
        masks = np.array(list(itertools.product([0, 1], repeat=P)), dtype=bool)
        lp = np.array([marg.logp(np.where(m)[0]) + m.sum() * np.log(PI0)
                       + (P - m.sum()) * np.log1p(-PI0) for m in masks])
        eb = np.array([ebic(An, b, m, gamma=1.0) for m in masks])
        t_enum = time.perf_counter() - t0
        lz = logsumexp(lp)
        post = np.exp(lp - lz)
        k_mode = int(np.argmax(lp))
        z_mode = masks[k_mode]
        z_samp = info["map_z"]
        k_samp = int(np.flatnonzero((masks == z_samp).all(axis=1))[0])
        incl_exact = post @ masks
        incl_samp = zs.reshape(-1, P).mean(axis=0)
        incl_chains = zs.mean(axis=1)
        z_ebic = masks[int(np.argmin(eb))]
        truth = sysd.truth[e]
        f1 = lambda S: eval_equation(names, S, np.ones(P), truth)["f1"]
        rows.append(dict(
            system=sysd.name, group=sysd.group, sigma=sig, seed=seed, eq=e, P=P,
            sampler_is_mode=int(k_samp == k_mode),
            post_mode=float(post[k_mode]), post_sampler_best=float(post[k_samp]),
            rank_sampler_best=int((lp > lp[k_samp]).sum()) + 1,
            incl_maxerr=float(np.max(np.abs(incl_exact - incl_samp))),
            chain_maxdiff=float(np.max(np.abs(incl_chains[0] - incl_chains[1]))),
            f1_mode=f1(z_mode), f1_sampler=f1(z_samp),
            f1_mode_pruned=f1(prune(An, b, z_mode.copy())),
            f1_sampler_pruned=f1(prune(An, b, z_samp.copy())),
            f1_ebic_exact=f1(z_ebic),
            f1_ebic_exact_pruned=f1(prune(An, b, z_ebic.copy())),
            t_gibbs=t_gibbs, t_enum=t_enum))
    return rows


if __name__ == "__main__":
    small = []
    for sysd in ALL_SYSTEMS:
        des = deployed_design(sysd, *make_data(sysd.name, 0.0, 0)[1:3], 0, 0.0)
        if len(des["names"]) <= 16:
            small.append(sysd)
    tasks = [(s_, sig, seed) for s_ in small for sig in SIGMAS for seed in SEEDS][SHARD::NSHARD]
    with open(OUT, "a") as f:
        for sysd, sig, seed in tasks:
            for row in run(sysd, sig, seed):
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(sysd.name, sig, seed, flush=True)
    print("DONE")
