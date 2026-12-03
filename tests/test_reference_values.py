"""Gate-1 test: the reference-check script runs end to end and passes."""

from __future__ import annotations

from turnip.reference_check import main


def test_reference_check_passes(capsys) -> None:
    """20k weeks is enough for the checks at a 0.05 tolerance (default 0.02 needs 200k)."""
    exit_code = main(["--n-weeks", "20000", "--env-episodes", "300", "--tol", "0.05"])
    captured = capsys.readouterr().out
    assert exit_code == 0, captured
    assert "all checks passed" in captured
    assert "env hindsight" in captured
