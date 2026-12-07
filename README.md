# Retail Sales & Revenue Analytics

An end-to-end data analytics project in Python. It generates a realistic (and deliberately messy) retail sales dataset, cleans it, calculates revenue metrics, runs exploratory analysis, produces charts, and prints data-driven business recommendations.

> **Note:** The dataset is synthetically generated with a fixed seed (`SEED = 42` in `generate_data.py`), so results are fully reproducible. Figures below come from that seeded run. If you change the seed or any generator setting, the numbers will change. All amounts are in INR; `L` = lakh (1,00,000).

## Folder Structure

```
retail_sales_analytics/
├── requirements.txt          # Python dependencies
├── generate_data.py          # Creates data/retail_sales.csv
├── analysis.py               # Cleaning + metrics + EDA + charts + recommendations
├── README.md
├── data/
│   └── retail_sales.csv      # Created by generate_data.py
└── outputs/                  # Created by analysis.py
    ├── monthly_revenue.png
    ├── top_categories.png
    └── payment_region_heatmap.png
```

## Setup & Run

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
python generate_data.py             # step 1: build data/retail_sales.csv
python analysis.py                  # step 2: run the analysis, save outputs/*.png
```

Requires Python 3.9+. Run the two scripts in this order; `analysis.py` prints a clear error if the CSV does not exist yet.

## Dataset

450 rows, 11 columns: `order_id, order_date, customer_id, customer_segment, category, product, region, payment_mode, quantity, unit_price, discount_pct`.

| Dimension | Values |
|---|---|
| Category | Apparel, Electronics, Home & Kitchen, Beauty & Care, Groceries |
| Region | North, South, East, West |
| Payment mode | UPI, Credit Card, Debit Card, COD |
| Customer segment | New, Returning, VIP |
| Period | Jun 2026 - Nov 2026 (festive uplift in Oct-Nov) |

Composition: 435 unique orders + 15 exact duplicate rows = 450 rows.

Missing values injected on purpose: `order_date` (4), `customer_segment` (17), `region` (13), `payment_mode` (14), `quantity` (10), `unit_price` (9), `discount_pct` (23).

## Methodology

### 1. Data cleaning
| Issue | Treatment | Rationale |
|---|---|---|
| Exact duplicate rows (15) | Removed; `order_id` uniqueness re-checked | Duplicates would inflate revenue |
| Missing `order_date` (4) | Rows dropped | Cannot be placed in the monthly trend |
| Missing segment / region / payment | Filled with `"Unknown"` | Keeps the order's revenue without guessing a label |
| Missing `unit_price` | Median price of the same product (fallback: category) | Product prices are stable |
| Missing `quantity` | Median quantity of the same category, minimum 1 | Robust to outliers |
| Missing `discount_pct` | Filled with 0 | Conservative: assumes no discount |

A cleaning summary is logged on every run. Result: **450 raw rows -> 431 clean rows, 0 missing values remaining.**

### 2. Metrics
- **Gross sales** = quantity x unit price
- **Discount amount** = gross sales x discount % / 100
- **Net revenue** = gross sales - discount amount
- **Average order value (AOV)** = net revenue / number of unique orders

### 3. Exploratory analysis
Group summaries (orders, units, gross, discount, net revenue, AOV, discount rate, revenue share) by category, month (with month-on-month growth), customer segment, payment mode and region. Charts are saved at 300 DPI.

### 4. Recommendations
Generated in code from the computed results, so they update automatically if the data changes.

## Key Findings

**Headline KPIs**

| Metric | Value |
|---|---|
| Orders (after cleaning) | 431 |
| Unique customers | 171 |
| Units sold | 1,036 |
| Gross sales | INR 26,01,375 |
| Discount given | INR 2,14,239 (8.24% of gross) |
| **Net revenue** | **INR 23,87,136** |
| **Average order value** | **INR 5,539** |

**Findings**
- **Electronics drives half of revenue.** It contributes 50.0% of net revenue from only 59 orders (AOV INR 20,227). Groceries has the most orders (105) but the lowest AOV (INR 2,226) and 9.8% of revenue.
- **Strong festive peak.** November net revenue is INR 7.79L (+91% vs October), the highest of the period; August is the low point at INR 1.95L.
- **New customers matter most here.** New customers generate 44.4% of revenue with the highest AOV (INR 6,089). VIPs are 15.0% of revenue with an AOV of INR 5,124, below the overall average, despite an 8.4% discount rate.
- **UPI dominates payments.** UPI accounts for 47.0% of revenue. COD makes up 14.2% of orders.
- **Regional gap.** South (28.6%) and North (28.1%) lead; East trails at 15.7%.

## Business Recommendations (summary)
1. Prioritise stock and marketing for Electronics; bundle with lower-ticket items to lift basket size.
2. Tighten discounting (highest rate: Home & Kitchen at 9.0%) and A/B-test lower discounts.
3. Prepare inventory and logistics ahead of the festive peak; run campaigns to lift off-peak months.
4. Move New customers to Returning with second-purchase offers.
5. Replace part of the VIP discount with bundles, early access and free delivery.
6. Encourage prepaid payments (UPI/card cashback) to reduce COD risk.
7. Replicate South's campaigns in East and review delivery times there.
8. Make key checkout fields mandatory and de-duplicate order exports.

## Charts

| File | Description |
|---|---|
| `outputs/monthly_revenue.png` | Monthly net revenue trend with value labels |
| `outputs/top_categories.png` | Net revenue and share by category |
| `outputs/payment_region_heatmap.png` | Net revenue by payment mode x region |

## Limitations
- The data is synthetic; real-world patterns (for example returns, cancellations, shipping costs) are not modelled.
- Six months of data cannot show year-on-year seasonality.
- Net revenue is before returns, taxes and cost of goods, so it is not profit.
- Electronics concentration is driven by high-ticket items (laptops, tablets); a few large orders can swing totals.

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn.