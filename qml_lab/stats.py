"""Shared paired statistical testing and Holm-Bonferroni correction utilities.

Single source of truth replacing copy-pasted ``_paired_ci`` / ``_holm`` helpers across
``experiments/``. Explicitly pairs parametric Student-t confidence intervals with exact
sign-flip (randomization) permutation p-values so small-n discrete separation (``se == 0``)
never emits a fabricated ``p = 0.0``: for ``n`` pairs, the exact discrete floor is
``2 / 2**n = 1 / 2**(n-1)`` two-sided (``0.0625`` at ``n = 5``) and ``1 / 2**n`` one-sided
(``0.03125`` at ``n = 5``).
"""
from __future__ import annotations

from itertools import product
import math
from typing import Any, Sequence

import numpy as np
from scipy import stats

__all__ = [
    "mean_std",
    "exact_sign_flip_test",
    "paired_ci",
    "holm_bonferroni",
    "holm_reject",
]


def mean_std(vals: Sequence[float]) -> dict[str, float]:
    """Return sample mean and Bessel-corrected sample standard deviation (ddof=1)."""
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def exact_sign_flip_test(diffs: Sequence[float], *, tol: float = 1e-12) -> dict[str, float | int]:
    """Exact paired sign-flip (randomization) permutation test over all ``2**n`` sign assignments.

    Under the sharp sign-symmetry null ``H_0: d_i =^d -d_i`` independently across ``n`` paired
    seeds, every sign assignment ``s in {-1, +1}^n`` is equiprobable with mass ``2^{-n}``.

    Returns both exact two-sided and one-sided p-values together with their discrete floors
    ``min_p_two_sided = 2 / 2**n`` (for ``n >= 2``, else ``1.0``) and
    ``min_p_one_sided = 1 / 2**n``.
    """
    d = np.asarray(diffs, dtype=float).reshape(-1)
    n = int(d.size)
    if n == 0:
        raise ValueError("diffs must be non-empty")
    if n > 20:
        raise ValueError(f"exact_sign_flip_test enumerates 2**n assignments; got n={n} > 20")

    total = 1 << n
    floor_one = 1.0 / float(total)
    floor_two = min(1.0, 2.0 / float(total))

    obs = float(d.sum())
    abs_obs = abs(obs)
    if abs_obs <= tol:
        return {
            "n": n,
            "n_permutations": total,
            "p_perm_two_sided": 1.0,
            "p_perm_one_sided": 1.0,
            "p_perm_floor_two_sided": floor_two,
            "p_perm_floor_one_sided": floor_one,
        }

    direction = 1.0 if obs > 0.0 else -1.0
    n_ge_two = 0
    n_ge_one = 0
    for signs in product((-1.0, 1.0), repeat=n):
        stat = float(np.dot(signs, d))
        if abs(stat) >= abs_obs - tol:
            n_ge_two += 1
        if direction * stat >= abs_obs - tol:
            n_ge_one += 1

    return {
        "n": n,
        "n_permutations": total,
        "p_perm_two_sided": float(n_ge_two / total),
        "p_perm_one_sided": float(n_ge_one / total),
        "p_perm_floor_two_sided": floor_two,
        "p_perm_floor_one_sided": floor_one,
    }


def paired_ci(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Compute paired difference ``a - b`` summary with 95% Student-t CI and exact permutation p-values.

    When ``se == 0`` and ``mean != 0`` (degenerate zero-variance separation across all seeds),
    Student's t-statistic is undefined (``p_t = None``) and ``p_value`` falls back to the exact
    two-sided sign-flip permutation p-value (``2 / 2**n``, e.g., ``0.0625`` at ``n = 5``) instead
    of fabricating ``p_value = 0.0``.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = int(d.size)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0

    perm = exact_sign_flip_test(d)
    p_perm_2s = float(perm["p_perm_two_sided"])
    p_perm_1s = float(perm["p_perm_one_sided"])
    floor_2s = float(perm["p_perm_floor_two_sided"])
    floor_1s = float(perm["p_perm_floor_one_sided"])

    se_tol = 1e-12 * max(1.0, abs(mean))
    degenerate_sep = False
    if n > 1 and se > se_tol:
        t_stat: float | None = float(mean / se)
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        half = tcrit * se
        p_t: float | None = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
        pval = p_t
        method = "paired_student_t"
    elif n > 1 and abs(mean) > 1e-12:
        # Zero-variance separation: Student-t is undefined; report exact sign-flip floor.
        degenerate_sep = True
        t_stat = None
        half = 0.0
        p_t = None
        pval = p_perm_2s
        method = "exact_sign_flip_permutation"
    else:
        t_stat = 0.0
        half = 0.0
        p_t = 1.0
        pval = 1.0
        method = "exact_tie" if n > 1 else "insufficient_n"

    low = mean - half
    high = mean + half
    sig_uncorr = bool((low > 0.0 or high < 0.0) if n > 1 else False)
    return {
        "n": n,
        "mean_diff": mean,
        "std_diff": sd,
        "ci95_half": half,
        "ci95_low": low,
        "ci95_high": high,
        "t_stat": t_stat,
        "p_value": float(pval),
        "p_t": p_t,
        "p_value_method": method,
        "p_perm_two_sided": p_perm_2s,
        "p_perm_one_sided": p_perm_1s,
        "p_perm_floor_two_sided": floor_2s,
        "p_perm_floor_one_sided": floor_1s,
        "degenerate_zero_variance": degenerate_sep,
        "significant_95": sig_uncorr,
        "significant_95_uncorrected": sig_uncorr,
        "per_seed_diff": [round(float(x), 6) for x in d],
    }


def holm_bonferroni(
    tests: dict[str, dict[str, Any]],
    keys: Sequence[str] | None = None,
    *,
    alpha: float = 0.05,
    inplace: bool = True,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down correction to ``tests[k]['p_value']`` (and permutation p-values)."""
    target_keys = list(tests.keys()) if keys is None else list(keys)
    order = sorted(target_keys, key=lambda k: float(tests[k]["p_value"]))
    m = len(order)
    running = 0.0
    out: dict[str, dict[str, Any]] = {}
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * float(tests[k]["p_value"]))
        running = max(running, adj)
        entry = {
            "p_holm": float(running),
            "holm_significant": bool(running < alpha),
        }
        out[k] = entry
        if inplace:
            tests[k].update(entry)

    # Also compute Holm-adjusted exact permutation p-values whenever present on all keys
    if target_keys and all("p_perm_two_sided" in tests[k] for k in target_keys):
        perm_order = sorted(target_keys, key=lambda k: float(tests[k]["p_perm_two_sided"]))
        running_perm = 0.0
        for i, k in enumerate(perm_order):
            adj_p = min(1.0, (m - i) * float(tests[k]["p_perm_two_sided"]))
            running_perm = max(running_perm, adj_p)
            out[k]["p_holm_perm_two_sided"] = float(running_perm)
            if inplace:
                tests[k]["p_holm_perm_two_sided"] = float(running_perm)

    return out


def holm_reject(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm step-down rejection flags for a mapping ``{name: p_value}``."""
    order = sorted(pvals.items(), key=lambda kv: float(kv[1]))
    m = len(order)
    out: dict[str, bool] = {}
    still_reject = True
    for i, (name, p) in enumerate(order):
        still_reject = still_reject and (float(p) <= alpha / (m - i))
        out[name] = bool(still_reject)
    return out
