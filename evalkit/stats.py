"""Statistics for comparing classifiers honestly. Standard library only.

Why this exists: "A scores 91% and B scores 89%" means nothing without the uncertainty. With 360 test rows an
accuracy has a margin of about +-3 points, so a 2-point gap is noise. Everything here answers one question:
*how sure are we?*

Rows are not always independent. Ten test rows made from one sentence template (or ten tickets from one customer) carry
little more information than one, and an interval that counts them as ten is too narrow. Every function that produces
uncertainty therefore accepts `clusters`, one label per row; rows with the same label are resampled, or have their sign
flipped, together. Without it (or with one row per label) the results are the textbook ones.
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


def _groups(items: list, clusters: list | None) -> list[list]:
    if clusters is None:
        return [[x] for x in items]
    if len(clusters) != len(items):
        raise ValueError("one cluster label per row is needed")
    d: dict = {}
    for x, c in zip(items, clusters):
        d.setdefault(c, []).append(x)
    return list(d.values())


def design_effect(values: list[float], clusters: list | None) -> float:
    """How many times larger the variance of the mean is than if the rows were independent (never below 1)."""
    groups, n = _groups(values, clusters), len(values)
    if len(groups) == n or len(groups) < 2:
        return 1.0 if len(groups) == n else float(n)
    mean = sum(values) / n
    independent = sum((v - mean) ** 2 for v in values) / n / n
    if independent == 0:                      # every row has the same value: nothing to estimate it from, assume the worst
        return n / len(groups)
    k = len(groups)
    clustered = k / (k - 1) * sum((sum(g) - mean * len(g)) ** 2 for g in groups) / n ** 2
    return max(1.0, clustered / independent)


def accuracy_interval(correct: list[bool], clusters: list | None = None) -> tuple[float, float]:
    """Wilson interval on the EFFECTIVE number of rows, n / design effect."""
    n = len(correct) / design_effect([float(c) for c in correct], clusters) if correct else 0
    return wilson_interval(sum(correct) / len(correct) * n if correct else 0, n)


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not sorted_values:
        raise ValueError("empty")
    k = (len(sorted_values) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def bootstrap_ci(stat, items: list, *, clusters: list | None = None, n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of `stat(items)`: resample the clusters (by default, the rows) with replacement and
    recompute. With few clusters (under ~30) it is still somewhat too narrow: read it as a lower bound on the doubt."""
    rng = random.Random(seed)
    groups = _groups(items, clusters)
    n = len(groups)
    vals = sorted(stat([x for _ in range(n) for x in groups[rng.randrange(n)]]) for _ in range(n_boot))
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
    Null hypothesis: both systems are equally likely to win a discordant row. Returns the p-value.
    It assumes the discordant rows are INDEPENDENT; when rows share a template use `cluster_sign_test`."""
    n = only_a_right + only_b_right
    if n == 0:
        return 1.0
    k = min(only_a_right, only_b_right)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cluster_sign_test(diffs: list[int], clusters: list | None = None) -> float:
    """McNemar for rows that come in clusters. Null hypothesis: within each cluster, A and B are interchangeable, so the
    cluster's net score (rows only A wins minus rows only B wins) is as likely to be +s as -s. The p-value is exact: the
    distribution of the total over every combination of signs. With one row per cluster it IS the exact McNemar test."""
    sums = [abs(sum(g)) for g in _groups(diffs, clusters)]
    dist = {0: 1}
    for s in sums:
        if s:
            nxt: Counter = Counter()
            for total, ways in dist.items():
                nxt[total + s] += ways
                nxt[total - s] += ways
            dist = nxt
    observed = abs(sum(diffs))
    return sum(w for t, w in dist.items() if abs(t) >= observed) / sum(dist.values())


def paired_difference(correct_a: list[bool], correct_b: list[bool], *, clusters: list | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare two systems on the SAME rows. Pairing matters: the rows both get right or both get wrong carry no
    information, so a paired comparison is much sharper than comparing two separate intervals."""
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("both systems must be scored on the same non-empty rows")
    only_a = sum(a and not b for a, b in zip(correct_a, correct_b))
    only_b = sum(b and not a for a, b in zip(correct_a, correct_b))
    n = len(correct_a)
    diffs = [int(a) - int(b) for a, b in zip(correct_a, correct_b)]
    lo, hi = bootstrap_ci(lambda xs: sum(xs) / len(xs), diffs, clusters=clusters, n_boot=n_boot, seed=seed)
    return {"n": n, "diff": (sum(correct_a) - sum(correct_b)) / n, "ci": (lo, hi), "only_a": only_a, "only_b": only_b,
            "p_value": cluster_sign_test(diffs, clusters), "p_mcnemar": mcnemar_exact(only_a, only_b),
            "design_effect": design_effect(diffs, clusters)}


def minimum_detectable_difference(n: int, discordant_rate: float, z: float = Z95, power_z: float = 0.8416,
                                  design_effect: float = 1.0) -> float:
    """Rough smallest accuracy difference a paired test on n rows can reliably (80% power) detect, given the share of
    rows on which the two systems disagree. Use it to decide, BEFORE running, whether the test set is big enough. Rows that share a
    template count for less: pass the design effect."""
    if n <= 0:
        raise ValueError("n must be positive")
    return (z + power_z) * math.sqrt(discordant_rate * design_effect / n)
