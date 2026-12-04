"""Statistics for comparing classifiers honestly. Standard library only.

Why this exists: "A scores 91% and B scores 89%" means nothing without the uncertainty. With 360 test rows an
accuracy has a margin of about +-3 points, so a 2-point gap is noise. Everything here answers one question:
*how sure are we?*
"""
from __future__ import annotations

import math
import random
from collections import Counter

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion. Better than the textbook normal interval for small n and for
    proportions near 0 or 1 (it never leaves [0, 1] and does not collapse to zero width at 100%)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not sorted_values:
        raise ValueError("empty")
    k = (len(sorted_values) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def bootstrap_ci(stat, items: list, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of `stat(items)`: resample the rows with replacement and recompute."""
    rng = random.Random(seed)
    n = len(items)
    vals = sorted(stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    a = (1 - level) / 2 * 100
    return (percentile(vals, a), percentile(vals, 100 - a))


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    """Unweighted mean of the per-class F1 over the classes that occur in gold or prediction."""
    classes = {g for g, _ in pairs} | {p for _, p in pairs}
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in pairs:
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    f1s = []
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append(2 * tp[c] / denom if denom else 0.0)
    return sum(f1s) / len(f1s)


def accuracy(pairs: list[tuple[str, str]]) -> float:
    return sum(g == p for g, p in pairs) / len(pairs) if pairs else 0.0


def mcnemar_exact(only_a_right: int, only_b_right: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs (rows where exactly one system is right).
    Null hypothesis: both systems are equally likely to win a discordant row. Returns the p-value."""
    n = only_a_right + only_b_right
    if n == 0:
        return 1.0
    k = min(only_a_right, only_b_right)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_difference(correct_a: list[bool], correct_b: list[bool], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare two systems on the SAME rows. Pairing matters: the rows both get right or both get wrong carry no
    information, so a paired comparison is much sharper than comparing two separate intervals."""
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("both systems must be scored on the same non-empty rows")
    only_a = sum(a and not b for a, b in zip(correct_a, correct_b))
    only_b = sum(b and not a for a, b in zip(correct_a, correct_b))
    n = len(correct_a)
    diffs = [int(a) - int(b) for a, b in zip(correct_a, correct_b)]
    lo, hi = bootstrap_ci(lambda xs: sum(xs) / len(xs), diffs, n_boot=n_boot, seed=seed)
    return {"n": n, "diff": (sum(correct_a) - sum(correct_b)) / n, "ci": (lo, hi), "only_a": only_a, "only_b": only_b,
            "p_value": mcnemar_exact(only_a, only_b)}


def minimum_detectable_difference(n: int, discordant_rate: float, z: float = Z95, power_z: float = 0.8416) -> float:
    """Rough smallest accuracy difference a paired test on n rows can reliably (80% power) detect, given the share of
    rows on which the two systems disagree. Use it to decide, BEFORE running, whether the test set is big enough."""
    if n <= 0:
        raise ValueError("n must be positive")
    return (z + power_z) * math.sqrt(discordant_rate / n)
