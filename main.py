"""Generate e-commerce DataFrames and persist them as Parquet files."""

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

import src.config as config
from src.data_generator import SyntheticDataGenerator

LOGGER = logging.getLogger(__name__)


def generate_and_save(
    output_dir: Optional[Path] = None,
) -> tuple[float, dict[str, Path]]:
    """Generate all datasets and save them as Parquet files.

    Args:
        output_dir: Destination directory. Defaults to the configured raw-data
            directory.

    Returns:
        The generation duration in seconds and a mapping of dataset names to
        their output file paths.
    """
    destination = output_dir if output_dir is not None else config.RAW_DATA_DIR
    destination.mkdir(parents=True, exist_ok=True)

    started_at = time.perf_counter()
    generator = SyntheticDataGenerator(
        num_customers=config.DEFAULT_NUM_CUSTOMERS,
        num_products=config.DEFAULT_NUM_PRODUCTS,
        num_orders=config.DEFAULT_NUM_ORDERS,
        seed=config.DEFAULT_RANDOM_SEED,
    )
    customers, products, orders = generator.generate_all()
    generation_seconds = time.perf_counter() - started_at

    datasets: dict[str, pd.DataFrame] = {
        "customers": customers,
        "products": products,
        "orders": orders,
    }
    files = {
        name: destination / f"{name}.parquet" for name in datasets
    }
    for name, dataframe in datasets.items():
        dataframe.to_parquet(files[name], index=False)
        LOGGER.info("Saved %s dataset to %s", name, files[name])

    return generation_seconds, files


def main() -> int:
    """Run the generator and print elapsed time and Parquet file sizes."""
    config.configure_logging()
    try:
        generation_seconds, files = generate_and_save()
        print(f"Generation time: {generation_seconds:.2f} seconds")
        for name, path in files.items():
            size_bytes = path.stat().st_size
            size_mib = size_bytes / (1024 * 1024)
            print(f"{name}: {path} ({size_mib:.2f} MiB, {size_bytes:,} bytes)")
    except Exception:
        LOGGER.exception("Failed to generate or save synthetic data")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
