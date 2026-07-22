"""
analysis.py
------------
Beginner-friendly data cleaning + exploratory data analysis (EDA)
for the retail sales dataset.

Run from the project root:
    python3 scripts/analysis.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv("data/sales_data.csv", parse_dates=["date"])
print(f"Loaded {len(df)} rows, {df.shape[1]} columns")
print(df.head())

# ---------------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------------
print("\n--- Missing values before cleaning ---")
print(df.isna().sum())

# Drop exact duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"\nDropped {before - len(df)} duplicate rows")

# Fill missing unit_price with the category's median price (simple, explainable strategy)
df["unit_price"] = df.groupby("category")["unit_price"].transform(
    lambda x: x.fillna(x.median())
)

# Recompute sales_amount for rows where unit_price was imputed, to keep data consistent
df["sales_amount"] = (
    df["units_sold"] * df["unit_price"] * (1 - df["discount_pct"] / 100)
).round(2)

print("\n--- Missing values after cleaning ---")
print(df.isna().sum())

# Feature engineering: useful derived columns for analysis & modeling
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.day_name()
df["is_weekend"] = df["date"].dt.weekday >= 5

df.to_csv("data/sales_data_clean.csv", index=False)
print("\nSaved cleaned data -> data/sales_data_clean.csv")

# ---------------------------------------------------------------
# 3. SUMMARY STATISTICS
# ---------------------------------------------------------------
print("\n--- Summary statistics ---")
print(df[["units_sold", "unit_price", "discount_pct", "sales_amount"]].describe())

summary = {
    "total_revenue": df["sales_amount"].sum(),
    "total_transactions": len(df),
    "avg_order_value": df["sales_amount"].mean(),
    "total_units_sold": df["units_sold"].sum(),
}
print("\nKey metrics:", summary)

# ---------------------------------------------------------------
# 4. VISUALIZATIONS  (saved to outputs/)
# ---------------------------------------------------------------

# 4a. Monthly revenue trend
monthly = df.groupby(df["date"].dt.to_period("M"))["sales_amount"].sum()
plt.figure(figsize=(10, 5))
monthly.plot(kind="line", marker="o", color="#2563eb")
plt.title("Monthly Revenue Trend")
plt.ylabel("Revenue ($)")
plt.xlabel("Month")
plt.tight_layout()
plt.savefig("outputs/monthly_revenue_trend.png")
plt.close()

# 4b. Revenue by category
cat_rev = df.groupby("category")["sales_amount"].sum().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=cat_rev.values, y=cat_rev.index, palette="viridis")
plt.title("Total Revenue by Category")
plt.xlabel("Revenue ($)")
plt.tight_layout()
plt.savefig("outputs/revenue_by_category.png")
plt.close()

# 4c. Revenue by region
region_rev = df.groupby("region")["sales_amount"].sum().sort_values(ascending=False)
plt.figure(figsize=(6, 5))
sns.barplot(x=region_rev.index, y=region_rev.values, palette="magma")
plt.title("Total Revenue by Region")
plt.ylabel("Revenue ($)")
plt.tight_layout()
plt.savefig("outputs/revenue_by_region.png")
plt.close()

# 4d. Sales by weekday
weekday_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
weekday_rev = df.groupby("weekday")["sales_amount"].sum().reindex(weekday_order)
plt.figure(figsize=(8, 5))
sns.barplot(x=weekday_rev.index, y=weekday_rev.values, palette="crest")
plt.title("Total Revenue by Day of Week")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/revenue_by_weekday.png")
plt.close()

# 4e. Customer segment distribution
plt.figure(figsize=(6, 6))
df["customer_segment"].value_counts().plot(
    kind="pie", autopct="%1.1f%%", colors=sns.color_palette("pastel")
)
plt.title("Transactions by Customer Segment")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/segment_distribution.png")
plt.close()

# 4f. Correlation heatmap (numeric features)
plt.figure(figsize=(7, 6))
numeric_cols = ["units_sold", "unit_price", "discount_pct", "marketing_spend", "sales_amount"]
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Between Numeric Features")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nAll charts saved to outputs/")

# Save summary metrics for the dashboard to reuse
import json
with open("outputs/summary_metrics.json", "w") as f:
    json.dump({
        "total_revenue": round(float(summary["total_revenue"]), 2),
        "total_transactions": int(summary["total_transactions"]),
        "avg_order_value": round(float(summary["avg_order_value"]), 2),
        "total_units_sold": int(summary["total_units_sold"]),
        "top_category": cat_rev.index[0],
        "top_region": region_rev.index[0],
        "monthly_labels": [str(p) for p in monthly.index],
        "monthly_values": [round(v, 2) for v in monthly.values],
        "category_labels": list(cat_rev.index),
        "category_values": [round(v, 2) for v in cat_rev.values],
        "region_labels": list(region_rev.index),
        "region_values": [round(v, 2) for v in region_rev.values],
    }, f, indent=2)

print("Saved outputs/summary_metrics.json for the dashboard")
