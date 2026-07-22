"""
build_notebook.py
-------------------
Generates notebooks/sales_analysis_walkthrough.ipynb — a beginner-friendly,
heavily-commented walkthrough of the whole project (cleaning -> EDA -> ML).

Written by hand as raw .ipynb JSON (no nbformat dependency needed).

Run from the project root:
    python3 scripts/build_notebook.py
"""

import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }

cells = []

cells.append(md("""# Retail Sales Analysis — Beginner Walkthrough

Welcome! This notebook walks through a **complete data analysis project** in Python, step by step:

1. Load the data
2. Clean it (handle missing values & duplicates)
3. Explore it (summary stats + charts)
4. Build a machine learning model to predict sales
5. Interpret the results

You don't need prior experience — each step explains *what* we're doing and *why*.

> Tip: Run cells top to bottom with `Shift + Enter`.
"""))

cells.append(md("""## 1. Setup

We import the libraries we need:
- **pandas** — for loading and manipulating tabular data (like Excel, but in code)
- **matplotlib / seaborn** — for making charts
- **scikit-learn** — for machine learning
"""))

cells.append(code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)
"""))

cells.append(md("""## 2. Load the Data

Our dataset (`data/sales_data.csv`) contains ~15,000 simulated retail transactions
across 2 years, with realistic patterns: seasonality, weekend spikes, discounts,
and some intentionally messy data (missing prices, a few duplicate rows) — because
real-world data is never perfectly clean, and cleaning it is a core skill.
"""))

cells.append(code("""df = pd.read_csv("../data/sales_data.csv", parse_dates=["date"])

print(f"Rows: {len(df):,}  |  Columns: {df.shape[1]}")
df.head()
"""))

cells.append(md("""## 3. Clean the Data

Before analyzing anything, we always check: *is the data trustworthy?*

We'll check for:
- **Missing values** — did every transaction record a price?
- **Duplicate rows** — was any transaction accidentally logged twice?
"""))

cells.append(code("""print("Missing values per column:")
print(df.isna().sum())

print(f"\\nDuplicate rows: {df.duplicated().sum()}")
"""))

cells.append(md("""We found some missing `unit_price` values and a few duplicate rows.

**Our cleaning strategy:**
- Drop exact duplicate rows (they're logging errors, not real extra sales)
- Fill missing prices with the **median price for that product category** — this is
  more accurate than using the overall average, since categories have very
  different price ranges (Electronics vs. Beauty, for example).
"""))

cells.append(code("""# Drop duplicates
df = df.drop_duplicates()

# Fill missing prices using each category's median price
df["unit_price"] = df.groupby("category")["unit_price"].transform(
    lambda x: x.fillna(x.median())
)

# Recompute sales_amount so it stays consistent with the filled-in prices
df["sales_amount"] = (
    df["units_sold"] * df["unit_price"] * (1 - df["discount_pct"] / 100)
).round(2)

# Add a few useful derived columns
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.day_name()
df["is_weekend"] = df["date"].dt.weekday >= 5

print("Missing values after cleaning:")
print(df.isna().sum().sum(), "total missing values remain")
"""))

cells.append(md("""## 4. Explore the Data (EDA)

Now that the data is clean, let's understand it. We'll look at:
- Overall summary statistics
- Revenue trends over time
- Which categories, regions, and days drive the most revenue
"""))

cells.append(code("""df[["units_sold", "unit_price", "discount_pct", "sales_amount"]].describe()
"""))

cells.append(code("""total_revenue = df["sales_amount"].sum()
avg_order_value = df["sales_amount"].mean()

print(f"Total revenue:     ${total_revenue:,.2f}")
print(f"Total orders:      {len(df):,}")
print(f"Avg order value:   ${avg_order_value:,.2f}")
"""))

cells.append(md("### 4a. Monthly Revenue Trend"))

cells.append(code("""monthly = df.groupby(df["date"].dt.to_period("M"))["sales_amount"].sum()

monthly.plot(kind="line", marker="o", color="#2563eb", figsize=(10, 5))
plt.title("Monthly Revenue Trend")
plt.ylabel("Revenue ($)")
plt.xlabel("Month")
plt.tight_layout()
plt.show()
"""))

cells.append(md("Notice the spike around November–December — that's the simulated holiday shopping season."))

cells.append(md("### 4b. Revenue by Category and Region"))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cat_rev = df.groupby("category")["sales_amount"].sum().sort_values(ascending=False)
sns.barplot(x=cat_rev.values, y=cat_rev.index, ax=axes[0], color="#2563eb")
axes[0].set_title("Revenue by Category")
axes[0].set_xlabel("Revenue ($)")

region_rev = df.groupby("region")["sales_amount"].sum().sort_values(ascending=False)
sns.barplot(x=region_rev.index, y=region_rev.values, ax=axes[1], color="#16a34a")
axes[1].set_title("Revenue by Region")
axes[1].set_ylabel("Revenue ($)")

plt.tight_layout()
plt.show()
"""))

cells.append(md("### 4c. Correlation Between Numeric Features\n\nThis helps us understand which factors move together — useful context before we build a model."))

cells.append(code("""numeric_cols = ["units_sold", "unit_price", "discount_pct", "marketing_spend", "sales_amount"]

plt.figure(figsize=(7, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 5. Build a Machine Learning Model

**Goal:** predict a transaction's `sales_amount` from its other attributes
(category, region, units sold, price, discount, marketing spend, etc).

This is a *supervised regression* problem — a great first ML project because:
- The target (`sales_amount`) is a number we're trying to predict
- We have clear, interpretable features
- We can measure success with well-known metrics (MAE, RMSE, R²)

We'll use a **Random Forest Regressor** — a robust, beginner-friendly model that
handles both numeric and categorical data well and rarely needs much tuning.
"""))

cells.append(code("""from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

numeric_features = ["units_sold", "unit_price", "discount_pct", "marketing_spend"]
categorical_features = ["region", "category", "customer_segment", "channel", "is_weekend"]

X = df[numeric_features + categorical_features]
y = df["sales_amount"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training rows: {len(X_train):,}  |  Test rows: {len(X_test):,}")
"""))

cells.append(md("""### 5a. Preprocessing + Pipeline

Machine learning models need numbers, not text categories. We use a
`OneHotEncoder` to turn categories like `"region": "North"` into numeric columns
the model can understand, and bundle it with the model in a single `Pipeline`
so preprocessing and prediction always happen together correctly.
"""))

cells.append(code("""preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
    remainder="passthrough",
)

model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)),
])

model.fit(X_train, y_train)
print("Model trained!")
"""))

cells.append(md("### 5b. Evaluate the Model"))

cells.append(code("""y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE  (avg dollar error):        ${mae:.2f}")
print(f"RMSE (penalizes big misses):    ${rmse:.2f}")
print(f"R^2  (variance explained):      {r2:.3f}  (closer to 1.0 is better)")
"""))

cells.append(code("""plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.3, s=15, color="#2563eb")
lims = [0, max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual Sales Amount ($)")
plt.ylabel("Predicted Sales Amount ($)")
plt.title(f"Predicted vs Actual (R² = {r2:.3f})")
plt.legend()
plt.tight_layout()
plt.show()
"""))

cells.append(md("### 5c. Which Features Matter Most?"))

cells.append(code("""ohe = model.named_steps["preprocess"].named_transformers_["cat"]
cat_names = ohe.get_feature_names_out(categorical_features)
all_names = list(cat_names) + numeric_features

importances = pd.Series(
    model.named_steps["regressor"].feature_importances_, index=all_names
).sort_values(ascending=False).head(10)

importances.sort_values().plot(kind="barh", color="#16a34a", figsize=(8, 6))
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 6. Save the Model for Later Use

Once you're happy with a model, save it so you don't have to retrain it every time.
"""))

cells.append(code("""import joblib

joblib.dump(model, "../models/sales_prediction_model_from_notebook.joblib")
print("Model saved!")

# Example: load it back and make a prediction on a brand-new transaction
loaded_model = joblib.load("../models/sales_prediction_model_from_notebook.joblib")

new_transaction = pd.DataFrame([{
    "units_sold": 3,
    "unit_price": 120.0,
    "discount_pct": 10,
    "marketing_spend": 500.0,
    "region": "North",
    "category": "Electronics",
    "customer_segment": "Premium",
    "channel": "Online",
    "is_weekend": True,
}])

predicted_sales = loaded_model.predict(new_transaction)[0]
print(f"Predicted sales amount: ${predicted_sales:.2f}")
"""))

cells.append(md("""## 7. Next Steps (Ideas to Extend This Project)

Now that you've got the fundamentals working, here are ways to push further:

- **Try a different target**: predict `units_sold` instead of `sales_amount`
- **Try a classification problem**: predict whether `discount_pct > 0` (was this order discounted?)
- **Add more features**: e.g. days since last holiday, rolling 7-day average sales
- **Compare models**: try `LinearRegression` or `GradientBoostingRegressor` and compare R² scores
- **Deploy it**: wrap the model in a simple Flask/FastAPI app so it can serve predictions live
- **Open `dashboard/index.html`** in your browser to see all these results in a polished report

Great work getting through a full data analysis + ML pipeline! 🎉
"""))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("notebooks/sales_analysis_walkthrough.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)

print("Notebook written -> notebooks/sales_analysis_walkthrough.ipynb")
