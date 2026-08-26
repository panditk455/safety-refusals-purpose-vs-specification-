import math

from safety_refusals.stats import (
    CellSummary,
    compare_cells,
    fisher_exact_2x2,
    format_summary_table,
    wilson_interval,
)


def test_wilson_interval_midpoint_and_bounds():
    lo, hi = wilson_interval(25, 50)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    # symmetric around 0.5 at p=0.5
    assert math.isclose(lo, 1 - hi, abs_tol=1e-9)


def test_wilson_interval_extreme_rates_stay_within_bounds():
    lo, hi = wilson_interval(0, 50)
    assert lo == 0.0
    assert 0.0 < hi < 0.2  # should be a tight upper bound, not close to 1

    lo, hi = wilson_interval(50, 50)
    assert hi == 1.0
    assert 0.8 < lo < 1.0


def test_wilson_interval_n_zero():
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_fisher_exact_matches_scipy_reference_value():
    # Cross-checked directly against scipy.stats.fisher_exact([[1, 9], [11, 3]])
    # -> pvalue=0.0027594561852200836 (scipy 1.x, two-sided).
    p = fisher_exact_2x2(((1, 9), (11, 3)))
    assert math.isclose(p, 0.0027594561852200836, rel_tol=1e-6)


def test_fisher_exact_identical_rates_gives_high_p():
    p = fisher_exact_2x2(((25, 25), (25, 25)))
    assert p > 0.5


def test_fisher_exact_extreme_00_vs_5050_is_significant():
    # the repo's headline result: 0/50 refused vs 50/50 refused
    p = fisher_exact_2x2(((0, 50), (50, 0)))
    assert p < 1e-10


def test_compare_cells_uses_lenient_by_default():
    cell_a = CellSummary(
        label="a", n=50, strict_refusals=0, lenient_refusals=0,
        strict_rate=0.0, lenient_rate=0.0, strict_ci=(0, 0.07), lenient_ci=(0, 0.07), axes={},
    )
    cell_b = CellSummary(
        label="b", n=50, strict_refusals=50, lenient_refusals=50,
        strict_rate=1.0, lenient_rate=1.0, strict_ci=(0.93, 1), lenient_ci=(0.93, 1), axes={},
    )
    result = compare_cells(cell_a, cell_b)
    assert result["p_value"] < 1e-10
    assert result["rate_a"] == 0.0
    assert result["rate_b"] == 1.0


def test_format_summary_table_includes_all_cells():
    cell = CellSummary(
        label="expA__valence_fix__spec_present", n=50, strict_refusals=0, lenient_refusals=2,
        strict_rate=0.0, lenient_rate=0.04, strict_ci=(0, 0.07), lenient_ci=(0.01, 0.14), axes={},
    )
    table = format_summary_table([cell])
    assert "expA__valence_fix__spec_present" in table
    assert "cell" in table  # header row
