"""Generate synthetic e-commerce DataFrames and compatible CSV files."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from src.config import (
    DEFAULT_NUM_CUSTOMERS,
    DEFAULT_NUM_ORDERS,
    DEFAULT_NUM_PRODUCTS,
    DEFAULT_RANDOM_SEED,
    RAW_DATA_DIR,
    configure_logging,
)

LOGGER = logging.getLogger(__name__)
PRODUCT_CATEGORIES = ["Electronics", "Clothing", "Home", "Sports", "Books"]
PARETO_SHAPE = 1.16
ORDER_CHUNK_SIZE = 50_000


class SyntheticDataGenerator:
    """Generate reproducible synthetic e-commerce data in pandas DataFrames.

    The highest-volume 20% customer segment is assigned 80% of orders. Orders
    within that segment are allocated using Pareto-distributed weights.
    """

    def __init__(
        self,
        num_customers: int = DEFAULT_NUM_CUSTOMERS,
        num_products: int = DEFAULT_NUM_PRODUCTS,
        num_orders: int = DEFAULT_NUM_ORDERS,
        seed: Optional[int] = DEFAULT_RANDOM_SEED,
    ) -> None:
        """Set dataset sizes and initialize seeded Faker and NumPy generators."""
        if num_customers < 1:
            raise ValueError("num_customers must be at least 1")
        if num_products < 1:
            raise ValueError("num_products must be at least 1")
        if num_orders < 0:
            raise ValueError("num_orders cannot be negative")

        self.num_customers = num_customers
        self.num_products = num_products
        self.num_orders = num_orders
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.fake = Faker()
        if seed is not None:
            self.fake.seed_instance(seed)

    def generate_customers(self) -> pd.DataFrame:
        """Create customer records with normally distributed ages."""
        LOGGER.info("Generating %d customers", self.num_customers)
        ages = np.rint(
            self.rng.normal(loc=35, scale=10, size=self.num_customers)
        ).clip(18, 90).astype(int)
        customer_ids = np.char.mod(
            "C%06d", np.arange(1, self.num_customers + 1)
        )

        rows = [
            {
                "customer_id": customer_ids[index],
                "name": self.fake.name(),
                "email": self.fake.unique.email(),
                "age": ages[index],
                "city": self.fake.city(),
                "country": self.fake.country(),
                "registration_date": self.fake.date_between(
                    start_date="-5y", end_date="today"
                ),
            }
            for index in tqdm(
                range(self.num_customers),
                desc="Generating customers",
                unit="customer",
            )
        ]
        return pd.DataFrame(
            rows,
            columns=[
                "customer_id",
                "name",
                "email",
                "age",
                "city",
                "country",
                "registration_date",
            ],
        )

    def generate_products(self) -> pd.DataFrame:
        """Create product records with prices, inventory, and ratings."""
        LOGGER.info("Generating %d products", self.num_products)
        product_ids = np.char.mod(
            "P%06d", np.arange(1, self.num_products + 1)
        )
        products = pd.DataFrame(
            {
                "product_id": product_ids,
                "name": [
                    self.fake.catch_phrase()
                    for _ in tqdm(
                        range(self.num_products),
                        desc="Generating products",
                        unit="product",
                    )
                ],
                "category": self.rng.choice(
                    PRODUCT_CATEGORIES, size=self.num_products
                ),
                "price": np.round(
                    self.rng.uniform(10.0, 500.0, size=self.num_products), 2
                ),
                "stock": self.rng.integers(0, 1_001, size=self.num_products),
                "rating": np.round(
                    self.rng.uniform(1.0, 5.0, size=self.num_products), 1
                ),
            }
        )
        return products

    def generate_orders(
        self,
        customers: Optional[pd.DataFrame] = None,
        products: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Create orders referencing customers and products.

        Args:
            customers: Optional customer DataFrame to use for customer IDs.
                If omitted, IDs for the configured customer count are used.
            products: Optional product DataFrame to use for product IDs.
                If omitted, IDs for the configured product count are used.

        Returns:
            An order DataFrame with the requested order columns.
        """
        customer_ids = self._get_ids(
            customers,
            "customer_id",
            "C",
            self.num_customers,
        )
        product_ids = self._get_ids(
            products,
            "product_id",
            "P",
            self.num_products,
        )
        LOGGER.info("Generating %d orders", self.num_orders)

        high_customer_count = min(
            len(customer_ids), max(1, int(np.ceil(len(customer_ids) * 0.2)))
        )
        high_volume_ids = customer_ids[:high_customer_count]
        other_customer_ids = customer_ids[high_customer_count:]
        high_volume_order_count = (
            int(round(self.num_orders * 0.8))
            if len(other_customer_ids) > 0
            else self.num_orders
        )

        pareto_weights = self.rng.pareto(
            PARETO_SHAPE, size=high_customer_count
        ) + 1.0
        high_volume_customer_orders = self.rng.choice(
            high_volume_ids,
            size=high_volume_order_count,
            p=pareto_weights / pareto_weights.sum(),
        )
        other_customer_orders = (
            self.rng.choice(
                other_customer_ids,
                size=self.num_orders - high_volume_order_count,
            )
            if len(other_customer_ids) > 0
            else np.array([], dtype=str)
        )
        assigned_customer_ids = np.concatenate(
            [high_volume_customer_orders, other_customer_orders]
        )
        self.rng.shuffle(assigned_customer_ids)

        order_ids = np.char.mod("O%07d", np.arange(1, self.num_orders + 1))
        product_id_by_order = np.empty(self.num_orders, dtype=object)
        quantities = np.empty(self.num_orders, dtype=np.int16)
        order_dates = np.empty(self.num_orders, dtype="datetime64[D]")
        end_date = np.datetime64(pd.Timestamp.today().date(), "D")
        start_date = end_date - np.timedelta64(5 * 365, "D")
        date_range = int((end_date - start_date).astype(int)) + 1

        progress = tqdm(
            total=self.num_orders,
            desc="Generating orders",
            unit="order",
        )
        try:
            for start in range(0, self.num_orders, ORDER_CHUNK_SIZE):
                stop = min(start + ORDER_CHUNK_SIZE, self.num_orders)
                chunk_size = stop - start
                product_id_by_order[start:stop] = self.rng.choice(
                    product_ids, size=chunk_size
                )
                quantities[start:stop] = self.rng.integers(
                    1, 11, size=chunk_size
                )
                day_offsets = self.rng.integers(
                    0, date_range, size=chunk_size
                )
                order_dates[start:stop] = start_date + day_offsets.astype(
                    "timedelta64[D]"
                )
                progress.update(chunk_size)
        finally:
            progress.close()

        return pd.DataFrame(
            {
                "order_id": order_ids,
                "customer_id": assigned_customer_ids,
                "product_id": product_id_by_order,
                "quantity": quantities,
                "order_date": order_dates,
            }
        )

    def generate_all(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate customers, products, and orders, returning them in order."""
        customers = self.generate_customers()
        products = self.generate_products()
        orders = self.generate_orders(customers, products)
        return customers, products, orders

    @staticmethod
    def _get_ids(
        dataframe: Optional[pd.DataFrame],
        column: str,
        prefix: str,
        count: int,
    ) -> np.ndarray:
        """Get identifiers from a DataFrame or create the configured IDs."""
        if dataframe is None:
            return np.char.mod(f"{prefix}%06d", np.arange(1, count + 1))
        if column not in dataframe.columns:
            raise ValueError(f"DataFrame must contain a {column!r} column")
        if dataframe.empty:
            raise ValueError(f"DataFrame must contain at least one {column}")
        return dataframe[column].to_numpy(dtype=str)


def _write_csv(path: Path, dataframe: pd.DataFrame) -> None:
    """Write a pandas DataFrame to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False)
    LOGGER.info("Wrote %d rows to %s", len(dataframe), path)


def generate_data(
    num_customers: int = DEFAULT_NUM_CUSTOMERS,
    num_products: int = DEFAULT_NUM_PRODUCTS,
    num_orders: int = DEFAULT_NUM_ORDERS,
    output_dir: Path = RAW_DATA_DIR,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Path]:
    """Generate data and save the legacy Spark-compatible CSV files.

    This function preserves the original CSV-writing entry point. Use
    :class:`SyntheticDataGenerator` directly to receive the requested
    DataFrames.
    """
    generator = SyntheticDataGenerator(
        num_customers=num_customers,
        num_products=num_products,
        num_orders=num_orders,
        seed=seed,
    )
    customers, products, orders = generator.generate_all()
    output_dir.mkdir(parents=True, exist_ok=True)

    legacy_customers = customers.rename(
        columns={"registration_date": "signup_date"}
    )[
        ["customer_id", "name", "email", "city", "country", "signup_date"]
    ]
    legacy_products = products.rename(columns={"name": "product_name"})[
        ["product_id", "product_name", "category", "price"]
    ]
    prices = products.set_index("product_id")["price"]
    legacy_orders = orders.copy()
    legacy_orders["unit_price"] = legacy_orders["product_id"].map(prices)
    legacy_orders["total_amount"] = (
        legacy_orders["unit_price"] * legacy_orders["quantity"]
    ).round(2)
    legacy_rng = np.random.default_rng(None if seed is None else seed + 1)
    legacy_orders["status"] = legacy_rng.choice(
        ["completed", "processing", "cancelled", "returned"],
        size=len(legacy_orders),
        p=[0.78, 0.10, 0.08, 0.04],
    )
    legacy_orders["payment_method"] = legacy_rng.choice(
        ["credit_card", "debit_card", "paypal", "gift_card"],
        size=len(legacy_orders),
    )
    legacy_orders = legacy_orders[
        [
            "order_id",
            "customer_id",
            "product_id",
            "quantity",
            "order_date",
            "unit_price",
            "total_amount",
            "status",
            "payment_method",
        ]
    ]

    files = {
        "customers": output_dir / "customers.csv",
        "products": output_dir / "products.csv",
        "orders": output_dir / "orders.csv",
    }
    _write_csv(files["customers"], legacy_customers)
    _write_csv(files["products"], legacy_products)
    _write_csv(files["orders"], legacy_orders)
    return files


def main() -> None:
    """Generate the default synthetic dataset from the command line."""
    configure_logging()
    generate_data()


if __name__ == "__main__":
    main()
