# SPDX-License-Identifier: Apache-2.0
"""Exact two-sided McNemar binomial test, OL10 trinomial power math, and cluster bootstrap CIs."""

from __future__ import annotations

import math, random
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Sequence

MIN_BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class McNemarResult:
    b: int
    c: int
    n: int
    net_wins: int
    p_value_exact: Fraction
    p_value: float
    alpha: Fraction
    significant: bool
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "b": self.b, "c": self.c, "n": self.n, "net_wins": self.net_wins, "p_value": self.p_value,
            "p_value_numerator": self.p_value_exact.numerator, "p_value_denominator": self.p_value_exact.denominator,
            "alpha": float(self.alpha), "significant": self.significant, "direction": self.direction,
        }


@dataclass(frozen=True)
class PowerPoint:
    n_tasks: int
    discordance_q: float
    true_delta: float
    min_net_wins: int
    pure_power: float
    combined_power: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapCI:
    point_estimate: float
    ci_low: float
    ci_high: float
    n_tasks: int
    n_clusters: int
    n_draws: int
    seed: int
    alpha: float
    cluster_deltas: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _req_int(val: Any, name: str, lo: int = 0) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < lo:
        raise ValueError(f"{name} must be integer >= {lo}, got {val!r}")
    return val


def _to_alpha_fraction(alpha: Fraction | float) -> Fraction:
    if isinstance(alpha, Fraction):
        frac = alpha
    elif isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and math.isfinite(float(alpha)):
        frac = Fraction(str(alpha))
    else:
        raise ValueError(f"alpha must be finite number or Fraction, got {alpha!r}")
    if not (Fraction(0, 1) < frac < Fraction(1, 1)):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    return frac


def exact_mcnemar_fraction(b: int, c: int) -> Fraction:
    """Exact two-sided McNemar binomial p-value in arbitrary-precision integer arithmetic."""
    b, c = _req_int(b, "b"), _req_int(c, "c")
    n = b + c
    if n == 0:
        return Fraction(1, 1)
    denom = 1 << n
    return Fraction(min(denom, 2 * sum(math.comb(n, k) for k in range(max(b, c), n + 1))), denom)


def exact_mcnemar_test(b: int, c: int, alpha: Fraction | float = Fraction(1, 20)) -> McNemarResult:
    b, c = _req_int(b, "b"), _req_int(c, "c")
    af, pe = _to_alpha_fraction(alpha), exact_mcnemar_fraction(b, c)
    return McNemarResult(b, c, b + c, b - c, pe, float(pe), af, pe < af, "positive" if b > c else ("negative" if c > b else "tie"))


def _binom_pmf(n: int, k: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p))


def _positive_critical_b(n: int, af: Fraction) -> int | None:
    lhs, rhs, tail, crit = af.numerator * (1 << n), 2 * af.denominator, 0, None
    for b in range(n, n // 2, -1):
        tail += math.comb(n, b)
        if tail * rhs < lhs:
            crit = b
        else:
            break
    return crit


def trinomial_mcnemar_power(
    n_tasks: int = 200, discordance_q: float = 0.16, true_delta: float = 0.08,
    min_net_wins: int = 16, alpha: Fraction | float = Fraction(1, 20),
) -> PowerPoint:
    n_tasks, min_net_wins = _req_int(n_tasks, "n_tasks", 1), _req_int(min_net_wins, "min_net_wins", 0)
    if not math.isfinite(discordance_q) or not (0.0 < discordance_q <= 1.0):
        raise ValueError(f"discordance_q must lie in (0, 1], got {discordance_q!r}")
    if not math.isfinite(true_delta) or abs(true_delta) > discordance_q + 1e-12:
        raise ValueError(f"|true_delta| ({true_delta}) cannot exceed discordance_q ({discordance_q})")
    af = _to_alpha_fraction(alpha)
    r = max(0.0, min(1.0, max(0.0, min(1.0, (discordance_q + true_delta) / 2.0)) / discordance_q))
    pure = combined = 0.0
    for n in range(1, n_tasks + 1):
        b_crit = _positive_critical_b(n, af)
        if b_crit is None or (pn := _binom_pmf(n_tasks, n, discordance_q)) == 0.0:
            continue
        for b in range(b_crit, n + 1):
            p_bc = pn * _binom_pmf(n, b, r)
            pure += p_bc
            if 2 * b - n >= min_net_wins:
                combined += p_bc
    return PowerPoint(n_tasks, discordance_q, true_delta, min_net_wins, pure, combined)


def pool_c_regression_rejection_prob(n_tasks: int = 60, discordance_q: float = 0.16, true_regression: float = -0.10, max_net_losses: int = 2) -> float:
    n_tasks, max_net_losses = _req_int(n_tasks, "n_tasks", 1), _req_int(max_net_losses, "max_net_losses", 0)
    if not math.isfinite(discordance_q) or not (0.0 < discordance_q <= 1.0) or not math.isfinite(true_regression) or abs(true_regression) > discordance_q + 1e-12:
        raise ValueError("invalid discordance_q or true_regression")
    r_loss = max(0.0, min(1.0, max(0.0, min(1.0, (discordance_q - true_regression) / 2.0)) / discordance_q))
    prob = 0.0
    for n in range(max_net_losses + 1, n_tasks + 1):
        if (pn := _binom_pmf(n_tasks, n, discordance_q)) == 0.0:
            continue
        for c in range((n + max_net_losses) // 2 + 1, n + 1):
            prob += pn * _binom_pmf(n, c, r_loss)
    return prob


def cluster_bootstrap_ci(
    task_outcomes: Sequence[tuple[str, int, int]], n_draws: int = MIN_BOOTSTRAP_DRAWS, seed: int = 202601, alpha: float = 0.05,
) -> BootstrapCI:
    if not task_outcomes:
        raise ValueError("task_outcomes must be non-empty")
    n_draws = _req_int(n_draws, "n_draws", MIN_BOOTSTRAP_DRAWS)
    if not isinstance(seed, int) or isinstance(seed, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("invalid seed or alpha")
    by_cl: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tot2 = tot1 = 0
    for fam, arm2, arm1 in task_outcomes:
        if not isinstance(fam, str) or not fam.strip() or not isinstance(arm2, (bool, int)) or not isinstance(arm1, (bool, int)):
            raise ValueError("invalid cluster outcome")
        a2, a1 = int(arm2), int(arm1)
        if a2 not in (0, 1) or a1 not in (0, 1):
            raise ValueError("binary outcomes required")
        by_cl[fam].append((a2, a1))
        tot2 += a2
        tot1 += a1
    keys = sorted(by_cl)
    stats = [(len(by_cl[k]), sum(a2 - a1 for a2, a1 in by_cl[k])) for k in keys]
    deltas = {k: sum(a2 - a1 for a2, a1 in by_cl[k]) / len(by_cl[k]) for k in keys}
    k_n, rng, draws = len(stats), random.Random(seed), []
    for _ in range(n_draws):
        tn = td = 0
        for _ in range(k_n):
            cn, cd = stats[rng.randrange(k_n)]
            tn += cn
            td += cd
        draws.append(td / tn)
    draws.sort()
    lo = max(0, min(n_draws - 1, int(math.floor((alpha / 2.0) * (n_draws - 1)))))
    hi = max(0, min(n_draws - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_draws - 1)))))
    return BootstrapCI((tot2 - tot1) / len(task_outcomes), draws[lo], draws[hi], len(task_outcomes), k_n, n_draws, seed, alpha, deltas)
