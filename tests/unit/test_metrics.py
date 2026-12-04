import numpy as np
import pytest

from cat01.evaluation import metrics, push_analysis


def test_wilson_interval_edge_cases():
    lo, hi = metrics.wilson_interval(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35
    lo, hi = metrics.wilson_interval(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.8
    lo, hi = metrics.wilson_interval(50, 100)
    assert lo == pytest.approx(0.404, abs=0.01) and hi == pytest.approx(0.596, abs=0.01)


def test_logistic_fit_recovers_known_threshold():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 4, 4000)
    p = 1 / (1 + np.exp(-(6.0 - 3.0 * x)))  # J50 = 2.0
    y = rng.random(4000) < p
    assert metrics.critical_impulse(x, y) == pytest.approx(2.0, abs=0.05)


def test_critical_impulse_special_cases():
    x = np.array([1.0, 2.0, 3.0])
    assert metrics.critical_impulse(x, np.array([1, 1, 1])) == float("inf")
    assert metrics.critical_impulse(x, np.array([0, 0, 0])) == 0.0


def test_bootstrap_ci_contains_mean():
    data = np.random.default_rng(1).normal(5.0, 1.0, 500)
    lo, hi = metrics.bootstrap_ci(data, np.mean, 500)
    assert lo < 5.0 < hi and hi - lo < 0.3


def _row(cond, seed, success, impulse=1.0):
    return dict(
        condition=cond,
        state="stand",
        direction="left",
        impulse=impulse,
        duration=0.1,
        seed=seed,
        success=success,
        fell=not success,
    )


def test_paired_difference_uses_matched_units():
    rows = [_row("a", s, True) for s in range(20)] + [_row("b", s, s < 10) for s in range(20)]
    diff, lo, hi, n = push_analysis.paired_success_difference(rows, "a", "b")
    assert n == 20 and diff == pytest.approx(0.5) and lo > 0.2


def test_success_table_pools_and_intervals():
    rows = [_row("a", s, s % 2 == 0) for s in range(10)]
    k, n, lo, hi = push_analysis.success_table(rows)[("a", "stand", "left", 1.0)]
    assert (k, n) == (5, 10) and lo < 0.5 < hi


def test_outcomes_distinguish_falling_from_not_settling():
    r = dict(fell=False, success=False)  # stayed up but never settled
    assert push_analysis.outcome(r, "survived") and not push_analysis.outcome(r, "recovered")
    with pytest.raises(ValueError):
        push_analysis.outcome(r, "other")
