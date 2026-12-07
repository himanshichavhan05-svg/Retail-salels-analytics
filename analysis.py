"""
analysis.py
-----------
Retail Sales & Revenue Analytics pipeline.

Steps
  1. Load data/retail_sales.csv
  2. Clean it (duplicates, missing values) and log a cleaning summary
  3. Compute business metrics (gross sales, discount, net revenue, AOV)
  4. Run exploratory data analysis (category, month, segment, payment, region)
  5. Save high-DPI charts to outputs/
  6. Print data-driven business recommendations
"""

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: saves files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "retail_sales.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
DPI = 300

EXPECTED_COLUMNS = [
    "order_id", "order_date", "customer_id", "customer_segment", "category",
    "product", "region", "payment_mode", "quantity", "unit_price", "discount_pct",
]
CATEGORICAL_COLUMNS = ["customer_segment", "region", "payment_mode"]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("retail_analysis")

sns.set_theme(style="whitegrid", context="talk")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def inr(value: float) -> str:
    """Format a number as an Indian-rupee style string, e.g. 'INR 12,34,567'."""
    return f"INR {value:,.0f}"


def section(title: str) -> None:
    """Print a visible section header in the terminal."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
def load_data(path: Path) -> pd.DataFrame:
    """Read the CSV and verify that all expected columns exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python generate_data.py` first to create it."
        )
    df = pd.read_csv(path)
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")
    log.info("Loaded %d rows x %d columns from %s", len(df), df.shape[1], path.name)
    return df


# --------------------------------------------------------------------------- #
# 2. Clean
# --------------------------------------------------------------------------- #
def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw data and log every decision.

    Rules
      * Exact duplicate rows are removed (then duplicate order_ids as a safety net).
      * Rows with no order_date are dropped (cannot be placed on the time axis).
      * Missing categorical values (segment, region, payment mode) -> 'Unknown'.
      * Missing unit_price -> median price of the same product (fallback: category).
      * Missing quantity   -> median quantity of the same category (min 1).
      * Missing discount   -> 0 % (conservative: assume no discount was given).
    """
    df = raw.copy()
    summary = {"Rows in raw file": len(df)}

    missing_before = df.isna().sum()
    missing_before = missing_before[missing_before > 0]

    # --- Duplicates -------------------------------------------------------- #
    n_exact = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    n_id_dupes = int(df.duplicated(subset="order_id").sum())
    df = df.drop_duplicates(subset="order_id", keep="first").copy()
    summary["Exact duplicate rows removed"] = n_exact
    summary["Extra duplicate order_ids removed"] = n_id_dupes

    # --- Dates ------------------------------------------------------------- #
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    n_bad_dates = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"]).copy()
    summary["Rows dropped (missing/invalid date)"] = n_bad_dates

    # --- Categorical columns ----------------------------------------------- #
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        n_missing = int(df[col].isna().sum())
        df[col] = df[col].fillna("Unknown").astype(str)
        summary[f"{col}: filled with 'Unknown'"] = n_missing

    # --- Numeric columns --------------------------------------------------- #
    n_price = int(df["unit_price"].isna().sum())
    df["unit_price"] = df["unit_price"].fillna(df.groupby("product")["unit_price"].transform("median"))
    df["unit_price"] = df["unit_price"].fillna(df.groupby("category")["unit_price"].transform("median"))
    df["unit_price"] = df["unit_price"].round(2)
    summary["unit_price: imputed (product median)"] = n_price

    n_qty = int(df["quantity"].isna().sum())
    df["quantity"] = df["quantity"].fillna(df.groupby("category")["quantity"].transform("median"))
    df["quantity"] = df["quantity"].round().clip(lower=1).astype(int)
    summary["quantity: imputed (category median)"] = n_qty

    n_disc = int(df["discount_pct"].isna().sum())
    df["discount_pct"] = df["discount_pct"].fillna(0.0).clip(0, 100)
    summary["discount_pct: filled with 0"] = n_disc

    # --- Final integrity check -------------------------------------------- #
    remaining = int(df[EXPECTED_COLUMNS].isna().sum().sum())
    if remaining:
        raise ValueError(f"{remaining} missing values remain after cleaning.")
    summary["Rows in clean dataset"] = len(df)
    summary["Missing values remaining"] = remaining

    # --- Log the summary --------------------------------------------------- #
    log.info("---------------- CLEANING SUMMARY ----------------")
    log.info("Missing values found in raw data: %s", missing_before.to_dict())
    for key, value in summary.items():
        log.info("%-42s : %s", key, value)
    log.info("--------------------------------------------------")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Metrics
# --------------------------------------------------------------------------- #
def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add row-level financial metrics."""
    df = df.copy()
    df["gross_sales"] = df["quantity"] * df["unit_price"]
    df["discount_amount"] = df["gross_sales"] * df["discount_pct"] / 100
    df["net_revenue"] = df["gross_sales"] - df["discount_amount"]
    df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    return df


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline KPIs for the whole dataset."""
    orders = df["order_id"].nunique()
    gross = df["gross_sales"].sum()
    discount = df["discount_amount"].sum()
    net = df["net_revenue"].sum()
    return {
        "orders": orders,
        "customers": df["customer_id"].nunique(),
        "units": int(df["quantity"].sum()),
        "gross_sales": gross,
        "discount_amount": discount,
        "net_revenue": net,
        "discount_rate_pct": discount / gross * 100,
        "aov": net / orders,  # Average Order Value = net revenue / number of orders
    }


def print_kpis(kpis: dict) -> None:
    section("HEADLINE KPIs")
    print(f"Total orders          : {kpis['orders']:,}")
    print(f"Unique customers      : {kpis['customers']:,}")
    print(f"Units sold            : {kpis['units']:,}")
    print(f"Gross sales           : {inr(kpis['gross_sales'])}")
    print(f"Discount amount       : {inr(kpis['discount_amount'])}")
    print(f"Net revenue           : {inr(kpis['net_revenue'])}")
    print(f"Overall discount rate : {kpis['discount_rate_pct']:.2f}%")
    print(f"Average order value   : {inr(kpis['aov'])}")


# --------------------------------------------------------------------------- #
# 4. Exploratory Data Analysis
# --------------------------------------------------------------------------- #
def summarise_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Reusable group summary: orders, units, revenue, discount rate, AOV, share."""
    table = df.groupby(column).agg(
        orders=("order_id", "nunique"),
        units=("quantity", "sum"),
        gross_sales=("gross_sales", "sum"),
        discount_amount=("discount_amount", "sum"),
        net_revenue=("net_revenue", "sum"),
    )
    table["aov"] = table["net_revenue"] / table["orders"]
    table["discount_rate_pct"] = table["discount_amount"] / table["gross_sales"] * 100
    table["revenue_share_pct"] = table["net_revenue"] / table["net_revenue"].sum() * 100
    return table


def show(title: str, table: pd.DataFrame) -> None:
    """Print a summary table with tidy number formatting."""
    print(f"\n{title}")
    print(table.to_string(float_format=lambda x: f"{x:,.2f}"))


def run_eda(df: pd.DataFrame) -> dict:
    """Run all EDA aggregations, print them, and return them for charting."""
    section("EXPLORATORY DATA ANALYSIS")

    category = summarise_by(df, "category").sort_values("net_revenue", ascending=False)
    show("1) Category performance (sorted by net revenue)", category)

    monthly = summarise_by(df, "order_month").sort_index()
    monthly["mom_growth_pct"] = monthly["net_revenue"].pct_change() * 100
    monthly.index = monthly.index.strftime("%b %Y")
    show("2) Monthly revenue trend", monthly[["orders", "net_revenue", "aov", "mom_growth_pct"]])

    segment = summarise_by(df, "customer_segment").sort_values("net_revenue", ascending=False)
    show("3) Customer segment insights", segment)

    payment = summarise_by(df, "payment_mode").sort_values("net_revenue", ascending=False)
    show("4) Payment mode insights", payment)

    region = summarise_by(df, "region").sort_values("net_revenue", ascending=False)
    show("5) Regional performance", region)

    return {"category": category, "monthly": monthly, "segment": segment,
            "payment": payment, "region": region}


# --------------------------------------------------------------------------- #
# 5. Charts
# --------------------------------------------------------------------------- #
def plot_monthly_revenue(monthly: pd.DataFrame, path: Path) -> None:
    """Line chart of monthly net revenue with value labels."""
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(monthly))
    y = monthly["net_revenue"].to_numpy()

    ax.plot(x, y, marker="o", linewidth=3, markersize=9, color="#1f77b4")
    ax.fill_between(x, y, alpha=0.15, color="#1f77b4")
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi / 1e5:.1f}L", (xi, yi), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(monthly.index)
    ax.set_ylim(0, y.max() * 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1e5:.0f}L")
    ax.set_title("Monthly Net Revenue Trend", fontsize=18, fontweight="bold", pad=15)
    ax.set_xlabel("Month")
    ax.set_ylabel("Net revenue (INR lakhs)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved chart: %s", path.name)


def plot_top_categories(category: pd.DataFrame, path: Path) -> None:
    """Horizontal bar chart of net revenue by category, labelled with revenue share."""
    data = category.sort_values("net_revenue", ascending=True)  # largest bar on top
    colors = sns.color_palette("viridis", len(data))

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(data.index, data["net_revenue"], color=colors)
    for bar, share, value in zip(bars, data["revenue_share_pct"], data["net_revenue"]):
        ax.text(value + data["net_revenue"].max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value / 1e5:.1f}L  ({share:.1f}%)", va="center", fontsize=12)

    ax.set_xlim(0, data["net_revenue"].max() * 1.25)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e5:.0f}L")
    ax.set_title("Net Revenue by Product Category", fontsize=18, fontweight="bold", pad=15)
    ax.set_xlabel("Net revenue (INR lakhs)")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved chart: %s", path.name)


def plot_payment_region_heatmap(df: pd.DataFrame, path: Path) -> None:
    """Heatmap of net revenue (INR lakhs) by payment mode x region."""
    known = df[(df["payment_mode"] != "Unknown") & (df["region"] != "Unknown")]
    pivot = known.pivot_table(index="payment_mode", columns="region",
                              values="net_revenue", aggfunc="sum", fill_value=0) / 1e5

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5,
                cbar_kws={"label": "Net revenue (INR lakhs)"}, ax=ax)
    ax.set_title("Net Revenue: Payment Mode vs Region", fontsize=18, fontweight="bold", pad=15)
    ax.set_xlabel("Region")
    ax.set_ylabel("Payment mode")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved chart: %s", path.name)


def save_charts(df: pd.DataFrame, eda: dict) -> None:
    section("SAVING CHARTS")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_monthly_revenue(eda["monthly"], OUTPUT_DIR / "monthly_revenue.png")
    plot_top_categories(eda["category"], OUTPUT_DIR / "top_categories.png")
    plot_payment_region_heatmap(df, OUTPUT_DIR / "payment_region_heatmap.png")


# --------------------------------------------------------------------------- #
# 6. Recommendations
# --------------------------------------------------------------------------- #
def print_recommendations(kpis: dict, eda: dict) -> None:
    """Generate recommendations from the actual numbers (nothing is hard-coded)."""
    section("ACTIONABLE BUSINESS RECOMMENDATIONS")
    category, monthly = eda["category"], eda["monthly"]
    segment, payment, region = eda["segment"], eda["payment"], eda["region"]
    recs = []

    # 1. Category concentration and weakest category
    top_cat, low_cat = category.index[0], category.index[-1]
    recs.append(
        f"Double down on {top_cat}: it drives {category.loc[top_cat, 'revenue_share_pct']:.1f}% "
        f"of net revenue. Protect stock and ad budget here, and bundle it with "
        f"lower-ticket items to lift basket size. Reassess {low_cat} "
        f"({category.loc[low_cat, 'revenue_share_pct']:.1f}% share) with targeted offers or range changes."
    )

    # 2. Discount efficiency
    disc_cat = category["discount_rate_pct"].idxmax()
    recs.append(
        f"Tighten discounting: the overall discount rate is {kpis['discount_rate_pct']:.1f}% "
        f"({inr(kpis['discount_amount'])} given away). {disc_cat} has the highest rate at "
        f"{category.loc[disc_cat, 'discount_rate_pct']:.1f}%; cap deep discounts there and "
        f"A/B-test whether lower discounts hurt conversion."
    )

    # 3. Seasonality
    peak, trough = monthly["net_revenue"].idxmax(), monthly["net_revenue"].idxmin()
    recs.append(
        f"Plan around seasonality: {peak} is the peak month "
        f"({inr(monthly.loc[peak, 'net_revenue'])}) versus {trough} at the low "
        f"({inr(monthly.loc[trough, 'net_revenue'])}). Build inventory and logistics "
        f"capacity ahead of the festive peak, and run mid-season campaigns to lift off-peak months."
    )

    # 4. Customer segments
    known_seg = segment.drop(index="Unknown", errors="ignore")
    top_seg = known_seg["net_revenue"].idxmax()
    best_seg = known_seg["aov"].idxmax()
    if top_seg == best_seg:
        lead = (f"{top_seg} customers lead on both revenue share "
                f"({known_seg.loc[top_seg, 'revenue_share_pct']:.1f}%) and AOV "
                f"({inr(known_seg.loc[top_seg, 'aov'])})")
    else:
        lead = (f"{top_seg} customers contribute the most revenue "
                f"({known_seg.loc[top_seg, 'revenue_share_pct']:.1f}%) while {best_seg} customers "
                f"have the highest AOV ({inr(known_seg.loc[best_seg, 'aov'])})")
    recs.append(
        f"Convert and retain: {lead}. Use a second-purchase coupon to move New customers to "
        f"Returning, and protect repeat-buyer margins with loyalty points rather than blanket price cuts."
    )
    if "VIP" in known_seg.index:
        vip = known_seg.loc["VIP"]
        recs.append(
            f"Get more from VIPs: they place {vip['orders'] / known_seg['orders'].sum() * 100:.1f}% "
            f"of orders at an AOV of {inr(vip['aov'])} (overall AOV: {inr(kpis['aov'])}) while "
            f"receiving a discount rate of {vip['discount_rate_pct']:.1f}%. Swap part of the VIP "
            f"discount for premium bundles, early access and free delivery to raise basket size."
        )

    # 5. Payment mix
    if "COD" in payment.index:
        cod_share = payment.loc["COD", "orders"] / payment["orders"].sum() * 100
        prepaid = payment.drop(index=["COD", "Unknown"], errors="ignore")
        best_pay = prepaid["net_revenue"].idxmax()
        recs.append(
            f"Shift payments to prepaid: COD is {cod_share:.1f}% of orders (higher return/RTO risk "
            f"and cash-handling cost). {best_pay} is the strongest prepaid channel, so offer small "
            f"UPI/card cashback instead of broad price discounts."
        )

    # 6. Regional gap
    known_reg = region.drop(index="Unknown", errors="ignore")
    top_reg, low_reg = known_reg.index[0], known_reg.index[-1]
    recs.append(
        f"Close the regional gap: {top_reg} leads with {known_reg.loc[top_reg, 'revenue_share_pct']:.1f}% "
        f"of revenue while {low_reg} trails at {known_reg.loc[low_reg, 'revenue_share_pct']:.1f}%. "
        f"Replicate {top_reg}'s winning campaigns in {low_reg} and review delivery times there."
    )

    # 7. Data quality
    recs.append(
        "Fix data capture at source: the raw file had duplicate orders and blanks in key fields "
        "(segment, region, payment mode, price, quantity, discount). Make these fields mandatory "
        "at checkout and de-duplicate order exports to keep reporting trustworthy."
    )

    for i, rec in enumerate(recs, start=1):
        print(f"\n{i}. {rec}")
    print()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    try:
        raw = load_data(DATA_PATH)
    except (FileNotFoundError, ValueError) as err:
        log.error(err)
        sys.exit(1)

    clean = clean_data(raw)
    data = add_metrics(clean)

    kpis = compute_kpis(data)
    print_kpis(kpis)

    eda = run_eda(data)
    save_charts(data, eda)
    print_recommendations(kpis, eda)
    log.info("Analysis complete. Charts are in: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()