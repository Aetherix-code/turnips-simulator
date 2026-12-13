"""Gate-1 test: the reference-check script runs end to end and passes."""

from __future__ import annotations

from turnip.reference_check import Checker, check_best_theta, main


def test_reference_check_passes(capsys) -> None:
    """20k weeks is enough for the checks at a 0.05 tolerance (default 0.02 needs 200k)."""
    exit_code = main(["--n-weeks", "20000", "--env-episodes", "300", "--tol", "0.05"])
    captured = capsys.readouterr().out
    assert exit_code == 0, captured
    assert "all checks passed" in captured
    assert "env hindsight" in captured


def test_best_theta_mismatch_increments_failures(capsys) -> None:
    """A theta outside the 0.1 band counts as a failure, without a large sample."""
    checker = Checker()
    check_best_theta(checker, 2.2)
    assert checker.failures == 1
    assert "FAIL" in capsys.readouterr().out


def test_best_theta_within_tolerance_is_not_a_failure(capsys) -> None:
    checker = Checker()
    check_best_theta(checker, 2.0)
    check_best_theta(checker, 2.05)
    assert checker.failures == 0
    assert "FAIL" not in capsys.readouterr().out
