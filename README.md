# E-commerce Data Pipeline

A small, reproducible Python project that generates synthetic e-commerce data
and uses PySpark to summarize completed sales.

## Project structure

```text
.
├── data/
│   ├── processed/       # Spark CSV output folders
│   └── raw/             # Generated customers, products, and orders CSV files
├── notebooks/           # Space for exploratory Jupyter notebooks
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   └── spark_analytics.py
├── tests/
│   └── test_data_generator.py
├── .gitignore
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- Java 17 or newer (required by PySpark)

On Windows, install a Java 17 JDK from PowerShell if needed:

```powershell
winget install --id EclipseAdoptium.Temurin.17.JDK -e
```

After installation, completely close and reopen VS Code so its integrated
terminals inherit the updated environment. If you want to use an already-open
PowerShell terminal, refresh its environment from the saved user setting:

```powershell
$env:JAVA_HOME = [Environment]::GetEnvironmentVariable("JAVA_HOME", "User")
if (-not $env:JAVA_HOME) { throw "JAVA_HOME is not set for this user." }
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
java -version
```

Once `java -version` reports Java 17 or newer, run the Spark analytics command
from the project root.

From the project root, create and activate a virtual environment, then install
the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the pipeline

Generate the default 100,000 customers, 10,000 products, and 1,000,000 orders:

```powershell
python -m src.data_generator
```

Run the Spark analysis after data generation:

```powershell
python -m src.spark_analytics
```

To generate the same default-size datasets as Parquet files instead, run:

```powershell
python main.py
```

This writes `customers.parquet`, `products.parquet`, and `orders.parquet` to
`data/raw/`. Parquet support is provided by PyArrow in `requirements.txt`.

Run all three SalesAnalytics reports from the Parquet files:

```powershell
.\venv\Scripts\python.exe run_analytics.py
```

The `SalesAnalytics` class in `src/spark_analytics.py` can read those Parquet
files and calculate top customers, category totals, and monthly revenue growth.
It configures local Spark with 4 GB of memory, adaptive query execution, and
Kryo serialization:

```python
from src.spark_analytics import SalesAnalytics

analytics = SalesAnalytics()
orders = analytics.load_parquet("data/raw/orders.parquet")
products = analytics.load_parquet("data/raw/products.parquet")

top_customers = analytics.top_customers_by_revenue(orders, products)
category_sales = analytics.sales_by_category(orders, products)
monthly_trends = analytics.monthly_trends(orders, products)
```

The CSV generator writes `customers.csv`, `products.csv`, and `orders.csv` to
`data/raw/`. The CSV-based analytics command uses completed orders and writes
four Spark CSV output folders to `data/processed/`: `sales_by_category/`,
`monthly_revenue/`, `top_products/`, and `revenue_by_country/`. Each output
folder contains `part-00000.csv` and an `_SUCCESS` marker. Spark performs the
aggregations; the small result tables are written locally so Windows does not
need a separate `winutils.exe` installation.

To receive the generated tables directly as pandas DataFrames, use the class:

```python
from src.data_generator import SyntheticDataGenerator

generator = SyntheticDataGenerator(
    num_customers=200,
    num_products=40,
    num_orders=2_000,
    seed=7,
)
customers, products, orders = generator.generate_all()
```

`generate_data()` remains available to write Spark-compatible CSV files to
`data/raw/`. For smaller experiments, pass custom counts:

```python
from src.data_generator import generate_data

generate_data(num_customers=200, num_products=40, num_orders=2_000, seed=7)
```

Run the tests with:

```powershell
python -m pytest
```
