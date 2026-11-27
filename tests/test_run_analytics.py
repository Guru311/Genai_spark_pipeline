"""Tests for the standalone analytics runner."""

from pathlib import Path

import run_analytics


def test_require_file_reports_missing_parquet(tmp_path: Path) -> None:
    """A missing required input produces a clear FileNotFoundError."""
    missing = tmp_path / "orders.parquet"

    try:
        run_analytics._require_file(missing)
    except FileNotFoundError as error:
        assert "Run 'python main.py' first" in str(error)
    else:
        raise AssertionError("Expected FileNotFoundError")
