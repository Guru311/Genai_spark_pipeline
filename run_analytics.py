"""Run the main SalesAnalytics reports over the generated Parquet data."""

import logging
import time
from pathlib import Path

from pyspark.sql import DataFrame

from src.config import RAW_DATA_DIR, configure_logging
from src.spark_analytics import SalesAnalytics

LOGGER = logging.getLogger(__name__)


def _require_file(path: Path) -> None:
    """Raise a clear error when a required Parquet input is missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required input was not found: {path}. "
            "Run 'python main.py' first to generate the Parquet files."
        )


def run_analytics() -> None:
    """Load Parquet data, run and display all reports, and stop Spark."""
    analytics = SalesAnalytics(app_name="EcommerceSalesAnalyticsRunner")
    spark = analytics.create_spark_session()

    try:
        customers_path = RAW_DATA_DIR / "customers.parquet"
        products_path = RAW_DATA_DIR / "products.parquet"
        orders_path = RAW_DATA_DIR / "orders.parquet"
        for path in (customers_path, products_path, orders_path):
            _require_file(path)

        LOGGER.info("Loading e-commerce Parquet datasets")
        load_started = time.perf_counter()
        customers_df: DataFrame = analytics.load_parquet(customers_path)
        products_df: DataFrame = analytics.load_parquet(products_path)
        orders_df: DataFrame = analytics.load_parquet(orders_path)
        print(
            f"Data loading execution time: "
            f"{time.perf_counter() - load_started:.3f} seconds"
        )
        del customers_df  # Customer data is not required by the three reports.

        operations = (
            (
                "Top 10 customers by revenue",
                lambda: analytics.top_customers_by_revenue(
                    orders_df,
                    products_df,
                    n=10,
                ),
            ),
            (
                "Sales by category",
                lambda: analytics.sales_by_category(orders_df, products_df),
            ),
            (
                "Monthly revenue trends",
                lambda: analytics.monthly_trends(orders_df, products_df),
            ),
        )

        for label, operation in operations:
            started = time.perf_counter()
            result = operation()
            print(f"\n{label}:")
            result.show(truncate=False)
            print(f"{label} execution time: {time.perf_counter() - started:.3f} seconds")
    except Exception:
        LOGGER.exception("Analytics run failed")
        raise
    finally:
        spark.stop()
        LOGGER.info("Stopped Spark session")


def main() -> int:
    """Configure logging and run the analytics script."""
    configure_logging()
    try:
        run_analytics()
        return 0
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
