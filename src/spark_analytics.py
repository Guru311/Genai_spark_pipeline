"""Analyze generated e-commerce data with local PySpark."""

import logging
import os
import shutil
import sys
from glob import glob
from pathlib import Path
from typing import Optional

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    DateType,
    DecimalType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, configure_logging

LOGGER = logging.getLogger(__name__)

CUSTOMER_SCHEMA = StructType(
    [
        StructField("customer_id", StringType(), False),
        StructField("name", StringType(), True),
        StructField("email", StringType(), True),
        StructField("city", StringType(), True),
        StructField("country", StringType(), True),
        StructField("signup_date", DateType(), True),
    ]
)
PRODUCT_SCHEMA = StructType(
    [
        StructField("product_id", StringType(), False),
        StructField("product_name", StringType(), True),
        StructField("category", StringType(), True),
        StructField("price", DecimalType(10, 2), True),
    ]
)
ORDER_SCHEMA = StructType(
    [
        StructField("order_id", StringType(), False),
        StructField("customer_id", StringType(), True),
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("order_date", DateType(), True),
        StructField("unit_price", DecimalType(10, 2), True),
        StructField("total_amount", DecimalType(12, 2), True),
        StructField("status", StringType(), True),
        StructField("payment_method", StringType(), True),
    ]
)


def configure_java_environment() -> Optional[Path]:
    """Find Java and set JAVA_HOME before PySpark creates its gateway."""
    current_java_home = os.environ.get("JAVA_HOME")
    if current_java_home:
        java_home = Path(current_java_home)
        java_executable = java_home / "bin" / "java.exe"
        if java_executable.is_file():
            os.environ["PATH"] = (
                str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")
            )
            return java_home

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates = []
    for pattern in (
        str(Path(program_files) / "Eclipse Adoptium" / "jdk-17*" / "bin" / "java.exe"),
        str(Path(program_files) / "Java" / "jdk-17*" / "bin" / "java.exe"),
        str(Path(program_files) / "Eclipse Adoptium" / "jdk-21*" / "bin" / "java.exe"),
    ):
        candidates.extend(glob(pattern))

    if candidates:
        java_executable = Path(sorted(candidates)[-1])
        java_home = java_executable.parent.parent
        os.environ["JAVA_HOME"] = str(java_home)
        os.environ["PATH"] = (
            str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")
        )
        LOGGER.info("Configured JAVA_HOME to %s", java_home)
        return java_home

    LOGGER.error(
        "Java was not found. Install Java 17+ and set JAVA_HOME."
    )
    return None


class SalesAnalytics:
    """Run e-commerce sales analysis using a locally configured Spark session."""

    def __init__(
        self,
        app_name: str = "EcommerceSalesAnalytics",
        spark: Optional[SparkSession] = None,
    ) -> None:
        """Create an analytics helper, optionally reusing a Spark session."""
        self.app_name = app_name
        self.spark = spark

    def create_spark_session(self) -> SparkSession:
        """Create or return a local Spark session configured for 4 GB and Kryo."""
        if self.spark is None:
            java_home = configure_java_environment()
            if java_home is None:
                raise RuntimeError(
                    "Java 17+ was not found. Install a JDK and set JAVA_HOME."
                )
            LOGGER.info("Starting Spark application %s", self.app_name)
            self.spark = (
                SparkSession.builder.appName(self.app_name)
                .master("local[*]")
                .config("spark.driver.memory", "4g")
                .config("spark.executor.memory", "4g")
                .config("spark.sql.adaptive.enabled", "true")
                .config("spark.pyspark.python", sys.executable)
                .config("spark.pyspark.driver.python", sys.executable)
                .config(
                    "spark.serializer",
                    "org.apache.spark.serializer.KryoSerializer",
                )
                .getOrCreate()
            )
        return self.spark

    def load_parquet(self, path: str | Path) -> DataFrame:
        """Load a Parquet file or directory as a Spark DataFrame."""
        LOGGER.info("Loading Parquet data from %s", path)
        return self.create_spark_session().read.parquet(str(path))

    def top_customers_by_revenue(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
        n: int = 10,
    ) -> DataFrame:
        """Return the top N customers ranked by quantity-times-price spend."""
        if n < 1:
            raise ValueError("n must be at least 1")
        sales = self._sales_with_products(orders_df, products_df)
        return (
            sales.groupBy("customer_id")
            .agg(F.sum("revenue").alias("total_revenue"))
            .orderBy(F.col("total_revenue").desc())
            .limit(n)
        )

    def sales_by_category(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Summarize total revenue and units sold for each product category."""
        sales = self._sales_with_products(orders_df, products_df)
        return (
            sales.groupBy("category")
            .agg(
                F.sum("revenue").alias("revenue"),
                F.sum("quantity").alias("units_sold"),
            )
            .orderBy(F.col("revenue").desc())
        )

    def monthly_trends(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Calculate monthly revenue and growth from the previous month.

        Growth is expressed as a percentage. The first month, and any month
        following zero revenue, receives a null growth value.
        """
        sales = self._sales_with_products(orders_df, products_df)
        monthly_sales = (
            sales.withColumn("month", F.date_format("order_date", "yyyy-MM"))
            .groupBy("month")
            .agg(F.sum("revenue").alias("revenue"))
        )
        month_window = Window.orderBy("month")
        previous_revenue = F.lag("revenue").over(month_window)
        return (
            monthly_sales.withColumn(
                "previous_revenue", previous_revenue
            )
            .withColumn(
                "growth_percentage",
                F.when(
                    F.col("previous_revenue").isNull()
                    | (F.col("previous_revenue") == 0),
                    F.lit(None).cast("double"),
                ).otherwise(
                    (
                        (F.col("revenue") - F.col("previous_revenue"))
                        / F.col("previous_revenue")
                        * F.lit(100.0)
                    ).cast("double")
                ),
            )
            .drop("previous_revenue")
            .orderBy("month")
        )

    @staticmethod
    def _sales_with_products(
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Join orders to products and project the fields used by analyses."""
        orders = orders_df.alias("orders")
        products = products_df.alias("products")
        return (
            orders.join(
                products,
                F.col("orders.product_id") == F.col("products.product_id"),
                "inner",
            )
            .select(
                F.col("orders.customer_id").alias("customer_id"),
                F.col("products.category").alias("category"),
                F.col("orders.quantity").alias("quantity"),
                F.col("orders.order_date").alias("order_date"),
                (
                    F.col("orders.quantity") * F.col("products.price")
                ).alias("revenue"),
            )
        )


def create_spark_session(app_name: str = "EcommerceSalesAnalytics") -> SparkSession:
    """Create or retrieve a locally configured Spark session."""
    return SalesAnalytics(app_name=app_name).create_spark_session()


def _read_csv(spark: SparkSession, path: Path, schema: StructType) -> DataFrame:
    """Read a headered CSV file using its explicit schema."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input CSV was not found: {path}")
    return (
        spark.read.option("header", "true")
        .option("mode", "FAILFAST")
        .option("dateFormat", "yyyy-MM-dd")
        .schema(schema)
        .csv(str(path))
    )


def _write_csv_output(dataframe: DataFrame, destination: Path) -> None:
    """Write a small aggregate DataFrame to a CSV output directory."""
    if destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise NotADirectoryError(
                f"Expected an output directory at {destination}"
            )
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    # Aggregated outputs are small; pandas avoids the Windows winutils dependency.
    dataframe.toPandas().to_csv(
        destination / "part-00000.csv",
        index=False,
        encoding="utf-8",
    )
    (destination / "_SUCCESS").touch()
    LOGGER.info("Wrote Spark CSV output to %s", destination)


def run_analytics(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    spark: Optional[SparkSession] = None,
) -> dict[str, Path]:
    """Aggregate completed sales and save category, monthly, and product results.

    Args:
        raw_dir: Directory containing the generated CSV input files.
        output_dir: Directory that will contain the Spark CSV output folders.
        spark: Optional existing Spark session; if omitted, this function owns
            and stops the local session it creates.

    Returns:
        A mapping from analysis name to its Spark CSV output directory.
    """
    owns_spark = spark is None
    active_spark = spark if spark is not None else create_spark_session()
    output_paths = {
        "sales_by_category": output_dir / "sales_by_category",
        "monthly_revenue": output_dir / "monthly_revenue",
        "top_products": output_dir / "top_products",
        "revenue_by_country": output_dir / "revenue_by_country",
    }

    try:
        LOGGER.info("Reading source data from %s", raw_dir)
        customers = _read_csv(
            active_spark, raw_dir / "customers.csv", CUSTOMER_SCHEMA
        )
        products = _read_csv(active_spark, raw_dir / "products.csv", PRODUCT_SCHEMA)
        orders = _read_csv(active_spark, raw_dir / "orders.csv", ORDER_SCHEMA)
        completed_orders = orders.filter(F.col("status") == "completed")

        category_sales = (
            completed_orders.join(products, on="product_id", how="inner")
            .groupBy("category")
            .agg(
                F.sum("total_amount").alias("revenue"),
                F.countDistinct("order_id").alias("order_count"),
                F.sum("quantity").alias("units_sold"),
            )
            .orderBy(F.col("revenue").desc())
        )
        monthly_revenue = (
            completed_orders.withColumn(
                "month", F.date_format(F.col("order_date"), "yyyy-MM")
            )
            .groupBy("month")
            .agg(
                F.sum("total_amount").alias("revenue"),
                F.countDistinct("order_id").alias("order_count"),
            )
            .orderBy("month")
        )
        top_products = (
            completed_orders.join(products, on="product_id", how="inner")
            .groupBy("product_id", "product_name", "category")
            .agg(
                F.sum("total_amount").alias("revenue"),
                F.sum("quantity").alias("units_sold"),
                F.countDistinct("order_id").alias("order_count"),
            )
            .orderBy(F.col("revenue").desc())
            .limit(10)
        )
        country_revenue = (
            completed_orders.join(customers, on="customer_id", how="inner")
            .groupBy("country")
            .agg(
                F.sum("total_amount").alias("revenue"),
                F.countDistinct("order_id").alias("order_count"),
            )
            .orderBy(F.col("revenue").desc())
        )

        _write_csv_output(category_sales, output_paths["sales_by_category"])
        _write_csv_output(monthly_revenue, output_paths["monthly_revenue"])
        _write_csv_output(top_products, output_paths["top_products"])
        _write_csv_output(country_revenue, output_paths["revenue_by_country"])
        return output_paths
    except Exception:
        LOGGER.exception("PySpark analytics failed")
        raise
    finally:
        if owns_spark:
            active_spark.stop()
            LOGGER.info("Stopped Spark session")


def main() -> None:
    """Run analytics with the default project input and output directories."""
    configure_logging()
    run_analytics()


if __name__ == "__main__":
    main()
