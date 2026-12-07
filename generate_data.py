"""
generate_data.py
----------------
Generates a realistic, intentionally "messy" retail sales dataset
at data/retail_sales.csv.

The data contains:
  * ~450 rows across 5 categories, 4 regions, 4 payment modes, 3 customer segments
  * Dates spread across Jun-Nov 2026 with a festive-season (Oct-Nov) uplift
  * Randomly missing values in several columns
  * Exact duplicate order rows (as happens with double-submitted exports)

A fixed random seed (SEED = 42) makes the output fully reproducible.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42
N_UNIQUE_ORDERS = 435      # unique orders
N_DUPLICATES = 15          # duplicate rows appended -> 450 rows in total
N_CUSTOMERS = 200
START_DATE, END_DATE = "2026-06-01", "2026-11-30"

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "data" / "retail_sales.csv"

# Category -> sampling weight, max quantity per order, product catalogue (INR price)
CATALOG = {
    "Apparel": {
        "weight": 0.22, "max_qty": 3,
        "products": {"T-Shirt": 599, "Jeans": 1799, "Kurta": 1299,
                     "Jacket": 2999, "Sneakers": 2499},
    },
    "Electronics": {
        "weight": 0.14, "max_qty": 2,
        "products": {"Earbuds": 2499, "Smartwatch": 5999, "Bluetooth Speaker": 3499,
                     "Tablet": 18999, "Laptop": 45999},
    },
    "Home & Kitchen": {
        "weight": 0.20, "max_qty": 3,
        "products": {"Mixer Grinder": 3299, "Cookware Set": 2799, "Bedsheet Set": 1599,
                     "Air Fryer": 5499, "Water Bottle Set": 699},
    },
    "Beauty & Care": {
        "weight": 0.20, "max_qty": 4,
        "products": {"Face Serum": 899, "Perfume": 1999, "Hair Dryer": 1499,
                     "Moisturizer": 549, "Sunscreen": 399},
    },
    "Groceries": {
        "weight": 0.24, "max_qty": 6,
        "products": {"Basmati Rice 5kg": 649, "Olive Oil 1L": 899, "Tea Pack": 349,
                     "Dry Fruits Box": 1199, "Snacks Hamper": 499},
    },
}

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.27, 0.30, 0.18, 0.25]

PAYMENT_MODES = ["UPI", "Credit Card", "Debit Card", "COD"]
PAYMENT_WEIGHTS = [0.45, 0.25, 0.15, 0.15]

SEGMENTS = ["New", "Returning", "VIP"]
SEGMENT_WEIGHTS = [0.35, 0.45, 0.20]

DISCOUNT_LEVELS = [0, 5, 10, 15, 20, 25]
DISCOUNT_PROBS = {                      # VIPs receive deeper discounts
    "New":       [0.30, 0.25, 0.20, 0.15, 0.07, 0.03],
    "Returning": [0.30, 0.25, 0.20, 0.15, 0.07, 0.03],
    "VIP":       [0.15, 0.20, 0.25, 0.20, 0.12, 0.08],
}

# Relative order volume per month (festive uplift in Oct/Nov)
MONTH_WEIGHTS = {6: 0.13, 7: 0.14, 8: 0.15, 9: 0.15, 10: 0.19, 11: 0.24}

# Fraction of values blanked out per column to simulate missing data
MISSING_RATES = {
    "order_date": 0.01,
    "customer_segment": 0.04,
    "region": 0.03,
    "payment_mode": 0.03,
    "quantity": 0.02,
    "unit_price": 0.02,
    "discount_pct": 0.05,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def build_customers(rng: np.random.Generator) -> pd.DataFrame:
    """Create a customer master so each customer keeps a fixed segment and region."""
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(1, N_CUSTOMERS + 1)],
        "customer_segment": rng.choice(SEGMENTS, size=N_CUSTOMERS, p=SEGMENT_WEIGHTS),
        "region": rng.choice(REGIONS, size=N_CUSTOMERS, p=REGION_WEIGHTS),
    })


def sample_dates(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample order dates with month-level seasonality."""
    all_days = pd.date_range(START_DATE, END_DATE, freq="D")
    days_in_month = pd.Series(all_days.month).value_counts()
    # Per-day probability = month weight spread evenly across that month's days
    probs = np.array([MONTH_WEIGHTS[m] / days_in_month[m] for m in all_days.month])
    probs = probs / probs.sum()
    return rng.choice(all_days, size=n, p=probs)


def build_orders(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    """Build the clean (pre-noise) order table."""
    n = N_UNIQUE_ORDERS
    categories = list(CATALOG)
    cat_weights = [CATALOG[c]["weight"] for c in categories]

    chosen_customers = customers.sample(n=n, replace=True, random_state=SEED).reset_index(drop=True)
    chosen_categories = rng.choice(categories, size=n, p=cat_weights)

    products, prices, quantities = [], [], []
    for cat in chosen_categories:
        catalogue = CATALOG[cat]["products"]
        product = rng.choice(list(catalogue))
        base_price = catalogue[product]
        # +/-10% price variation (promo pricing, size variants, etc.)
        price = round(base_price * rng.uniform(0.90, 1.10), 2)
        products.append(product)
        prices.append(price)
        quantities.append(int(rng.integers(1, CATALOG[cat]["max_qty"] + 1)))

    discounts = [
        int(rng.choice(DISCOUNT_LEVELS, p=DISCOUNT_PROBS[seg]))
        for seg in chosen_customers["customer_segment"]
    ]

    df = pd.DataFrame({
        "order_date": pd.to_datetime(sample_dates(rng, n)),
        "customer_id": chosen_customers["customer_id"],
        "customer_segment": chosen_customers["customer_segment"],
        "category": chosen_categories,
        "product": products,
        "region": chosen_customers["region"],
        "payment_mode": rng.choice(PAYMENT_MODES, size=n, p=PAYMENT_WEIGHTS),
        "quantity": quantities,
        "unit_price": prices,
        "discount_pct": discounts,
    })

    # Sequential order IDs in chronological order
    df = df.sort_values("order_date").reset_index(drop=True)
    df.insert(0, "order_id", [f"ORD-{10001 + i}" for i in range(len(df))])
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")
    df["quantity"] = df["quantity"].astype("Int64")   # nullable int keeps CSV tidy
    return df


def inject_missing_values(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Blank out a random share of values in selected columns."""
    df = df.copy()
    for column, rate in MISSING_RATES.items():
        n_missing = int(round(rate * len(df)))
        idx = rng.choice(df.index, size=n_missing, replace=False)
        df.loc[idx, column] = pd.NA
    return df


def inject_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Append exact copies of random rows, then restore date ordering."""
    dupes = df.sample(n=N_DUPLICATES, random_state=SEED)
    combined = pd.concat([df, dupes], ignore_index=True)
    # Stable sort keeps duplicates next to their originals (like a real export)
    combined = combined.sort_values("order_id", kind="mergesort").reset_index(drop=True)
    return combined


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(SEED)

    customers = build_customers(rng)
    orders = build_orders(rng, customers)
    orders = inject_missing_values(orders, rng)
    orders = inject_duplicates(orders, rng)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    orders.to_csv(OUTPUT_PATH, index=False)

    print(f"Dataset saved to: {OUTPUT_PATH}")
    print(f"Rows written    : {len(orders)}  "
          f"({N_UNIQUE_ORDERS} unique orders + {N_DUPLICATES} duplicate rows)")
    print("\nMissing values injected per column:")
    print(orders.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()