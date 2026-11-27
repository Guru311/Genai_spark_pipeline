"""Tests for the Parquet generation script."""

from pathlib import Path

import pandas as pd

import main


def test_generate_and_save_writes_parquet_files(tmp_path: Path, monkeypatch) -> None:
    """Each generated DataFrame is saved as a readable Parquet file."""
    expected = (
        pd.DataFrame({"customer_id": ["C000001"]}),
        pd.DataFrame({"product_id": ["P000001"]}),
        pd.DataFrame({"order_id": ["O0000001"]}),
    )
    monkeypatch.setattr(
        main.SyntheticDataGenerator,
        "generate_all",
        lambda self: expected,
    )

    generation_seconds, files = main.generate_and_save(tmp_path)

    assert generation_seconds >= 0
    assert set(files) == {"customers", "products", "orders"}
    for name, dataframe in zip(files, expected):
        assert files[name].is_file()
        pd.testing.assert_frame_equal(pd.read_parquet(files[name]), dataframe)


def test_main_reports_failure_and_returns_nonzero(monkeypatch, caplog) -> None:
    """An unexpected generation error is logged and produces a failure code."""
    def fail_generation():
        raise RuntimeError("generation failed")

    monkeypatch.setattr(main, "generate_and_save", fail_generation)

    assert main.main() == 1
    assert "Failed to generate or save synthetic data" in caplog.text
