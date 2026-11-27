"""Tests for synthetic e-commerce data generation."""

import csv
from decimal import Decimal
from pathlib import Path

import pytest

from src.data_generator import SyntheticDataGenerator, generate_data


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Load a generated CSV file as dictionaries for assertions."""
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_generate_data_writes_related_csv_files(tmp_path: Path) -> None:
    """Generated orders reference existing records and have correct totals."""
    files = generate_data(
        num_customers=3,
        num_products=2,
        num_orders=8,
        output_dir=tmp_path,
        seed=7,
    )

    customers = _read_rows(files["customers"])
    products = _read_rows(files["products"])
    orders = _read_rows(files["orders"])
    customer_ids = {row["customer_id"] for row in customers}
    product_ids = {row["product_id"] for row in products}

    assert len(customers) == 3
    assert len(products) == 2
    assert len(orders) == 8
    for order in orders:
        assert order["customer_id"] in customer_ids
        assert order["product_id"] in product_ids
        assert Decimal(order["total_amount"]) == (
            Decimal(order["unit_price"]) * int(order["quantity"])
        )


def test_generate_data_rejects_empty_customer_or_product_sets(
    tmp_path: Path,
) -> None:
    """Orders cannot be generated without customers and products."""
    with pytest.raises(ValueError, match="num_customers"):
        generate_data(num_customers=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="num_products"):
        generate_data(num_products=0, output_dir=tmp_path)


def test_synthetic_generator_returns_valid_frames_and_pareto_split() -> None:
    """DataFrames meet the requested schema and order-concentration split."""
    generator = SyntheticDataGenerator(
        num_customers=20,
        num_products=10,
        num_orders=500,
        seed=17,
    )
    customers, products, orders = generator.generate_all()

    assert list(customers.columns) == [
        "customer_id",
        "name",
        "email",
        "age",
        "city",
        "country",
        "registration_date",
    ]
    assert list(products.columns) == [
        "product_id",
        "name",
        "category",
        "price",
        "stock",
        "rating",
    ]
    assert list(orders.columns) == [
        "order_id",
        "customer_id",
        "product_id",
        "quantity",
        "order_date",
    ]
    assert customers["age"].between(18, 90).all()
    assert products["price"].between(10, 500).all()
    assert products["stock"].between(0, 1000).all()
    assert products["rating"].between(1, 5).all()
    assert orders["quantity"].between(1, 10).all()
    assert set(orders["customer_id"]).issubset(set(customers["customer_id"]))
    assert set(orders["product_id"]).issubset(set(products["product_id"]))

    high_volume_customer_ids = set(customers["customer_id"].iloc[:4])
    high_volume_order_count = orders["customer_id"].isin(
        high_volume_customer_ids
    ).sum()
    assert high_volume_order_count == 400
