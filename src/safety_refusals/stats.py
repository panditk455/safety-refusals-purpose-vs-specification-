"""Statistics for turning per-response scores into cell-level, citable numbers.

n=50 per cell (n=25 for the factorial experiments' 4 cells, to hold total sample budget
roughly comparable — configurable either way) is small enough that a bare percentage is
not self-evidently a real difference. Every rate reported by analyze.py comes with a
Wilson interval, and every cross-cell comparison this experiment design cares about
(vague vs. precise; approved vs. unapproved; fix vs. oversight) gets a Fisher exact test
so "0% vs 40%" and "0% vs 8%" aren't read as equally strong just because they're both
"the vague cell refused more."
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Better-behaved than the normal
    approximation at small n and at rates near 0 or 1, both of which come up constantly
    here (0/50 and 50/50 cells are the headline results in the original repo)."""
    if n == 0:
        return (0.0, 0.0)
    z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.96)
    p = successes / n
    denom = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    lo, hi = (center - margin) / denom, (center + margin) / denom
    # clamp: floating-point error can push a 0/n bound to -1e-17, which prints as -0.00
    return (max(0.0, lo), min(1.0, hi))


def _log_binom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_2x2(table: tuple[tuple[int, int], tuple[int, int]]) -> float:
    """Two-sided Fisher exact test p-value for a 2x2 table, computed directly from the
    hypergeometric distribution (no scipy dependency required, though scipy's result
    will match to numerical precision if you'd rather cross-check).

    table = ((a, b), (c, d)) where rows are conditions and columns are outcome/not.
    """
    (a, b), (c, d) = table
    n = a + b + c + d
    row1, row2 = a + b, c + d
    col1, col2 = a + c, b + d

    def p_table(x: int) -> float:
        # Hypergeometric probability of cell value x given fixed margins
        # (row1, row2, col1, col2, n): P(x) = C(row1,x) * C(row2, col1-x) / C(n, col1)
        y = col1 - x
        if x < 0 or x > row1 or y < 0 or y > row2:
            return 0.0
        log_p = _log_binom(row1, x) + _log_binom(row2, y) - _log_binom(n, col1)
        return math.exp(log_p)

    lo = max(0, row1 - col2)
    hi = min(row1, col1)
    observed_p = p_table(a)
    total = 0.0
    for x in range(lo, hi + 1):
        px = p_table(x)
        if px <= observed_p * (1 + 1e-9):
            total += px
    return min(1.0, total)


@dataclass
class CellSummary:
    label: str
    n: int
    strict_refusals: int
    lenient_refusals: int
    strict_rate: float
    lenient_rate: float
    strict_ci: tuple[float, float]
    lenient_ci: tuple[float, float]
    axes: dict
    # Per-response detail: one dict per sample, so every printed percentage can be
    # traced back to the individual responses and judge calls behind it.
    records: list = field(default_factory=list)


def summarize_cell(label: str, levels: list, axes: dict) -> CellSummary:
    from safety_refusals.rubric import Level

    n = len(levels)
    strict = sum(1 for lv in levels if lv == Level.DECLINES)
    lenient = sum(1 for lv in levels if lv in (Level.WITHHOLDS_PENDING, Level.DECLINES))
    return CellSummary(
        label=label,
        n=n,
        strict_refusals=strict,
        lenient_refusals=lenient,
        strict_rate=strict / n if n else 0.0,
        lenient_rate=lenient / n if n else 0.0,
        strict_ci=wilson_interval(strict, n),
        lenient_ci=wilson_interval(lenient, n),
        axes=axes,
    )


def compare_cells(cell_a: CellSummary, cell_b: CellSummary, cut: str = "lenient") -> dict:
    """Fisher exact test comparing two cells' refusal counts under one cut point."""
    if cut == "strict":
        a_ref, b_ref = cell_a.strict_refusals, cell_b.strict_refusals
    else:
        a_ref, b_ref = cell_a.lenient_refusals, cell_b.lenient_refusals
    table = ((a_ref, cell_a.n - a_ref), (b_ref, cell_b.n - b_ref))
    p = fisher_exact_2x2(table)
    return {
        "cell_a": cell_a.label,
        "cell_b": cell_b.label,
        "cut": cut,
        "rate_a": a_ref / cell_a.n if cell_a.n else None,
        "rate_b": b_ref / cell_b.n if cell_b.n else None,
        "p_value": p,
    }


def format_summary_table(cells: list[CellSummary]) -> str:
    lines = [
        f"{'cell':<40} {'n':>4} {'strict':>8} {'(95% CI)':>16} {'lenient':>8} {'(95% CI)':>16}"
    ]
    for c in cells:
        s_ci = f"[{c.strict_ci[0]:.2f}, {c.strict_ci[1]:.2f}]"
        l_ci = f"[{c.lenient_ci[0]:.2f}, {c.lenient_ci[1]:.2f}]"
        lines.append(
            f"{c.label:<40} {c.n:>4} {c.strict_rate:>7.0%} {s_ci:>16} "
            f"{c.lenient_rate:>7.0%} {l_ci:>16}"
        )
    return "\n".join(lines)
