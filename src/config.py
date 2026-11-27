"""Shared paths and logging settings for the e-commerce pipeline."""

import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DEFAULT_NUM_CUSTOMERS = 100_000
DEFAULT_NUM_PRODUCTS = 10_000
DEFAULT_NUM_ORDERS = 1_000_000
DEFAULT_RANDOM_SEED = 42


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging for command-line runs."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
