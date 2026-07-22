# Retail Sales Analytics Project

A complete, beginner-friendly Python data analysis project: **data cleaning → exploratory analysis → machine learning → dashboard report.**

Everything runs locally with no API keys, accounts, or internet access needed (the dataset is generated on your machine).

---

## What's inside

```
sales_analytics_project/
├── data/
│   ├── sales_data.csv              # raw generated dataset (~15,000 transactions)
│   └── sales_data_clean.csv        # cleaned version (created by analysis.py)
├── notebooks/
│   └── sales_analysis_walkthrough.ipynb   # ⭐ start here — full guided walkthrough
├── scripts/
│   ├── generate_data.py            # creates the synthetic dataset
│   ├── analysis.py                 # cleaning + EDA + chart generation
│   ├── model.py                    # trains & evaluates the ML model
│   └── build_dashboard.py          # builds the HTML report
├── outputs/                        # charts (.png) + metrics (.json) land here
├── models/
│   └── sales_prediction_model.joblib   # trained model, ready to reuse
├── dashboard/
│   └── index.html                  # ⭐ open this in a browser — polished report
├── requirements.txt
└── README.md
```

## The dataset

A realistic, synthetic **retail sales dataset** covering 2 years of daily transactions:

| Column | Description |
|---|---|
| `date` | Transaction date |
| `region` | North / South / East / West |
| `category` | Electronics, Clothing, Home & Garden, Sports, Beauty |
| `customer_segment` | Regular, Premium, New Customer |
| `channel` | Online or In-Store |
| `units_sold` | Number of units in the transaction |
| `unit_price` | Price per unit ($) |
| `discount_pct` | Discount applied (0–20%) |
| `marketing_spend` | That day's marketing budget ($) |
| `sales_amount` | Final transaction revenue ($) |

It includes realistic quirks on purpose — seasonality (holiday spikes), weekend effects, a few missing prices, and a handful of duplicate rows — so the cleaning step is genuine, not just decorative.

## Quick start

**1. Install dependencies** (Python 3.9+ recommended):

```bash
pip install -r requirements.txt
```

**2. Generate the dataset:**

```bash
python scripts/generate_data.py
```

**3. Run the analysis** (cleans the data, saves charts to `outputs/`):

```bash
python scripts/analysis.py
```

**4. Train the machine learning model:**

```bash
python scripts/model.py
```

**5. Build the dashboard report:**

```bash
python scripts/build_dashboard.py
```

Then open **`dashboard/index.html`** in any web browser — no server needed.

**Or, skip straight to the guided experience:**

```bash
jupyter notebook notebooks/sales_analysis_walkthrough.ipynb
```

This notebook walks through every step above with explanations, so it's the best starting point if you're learning.

## What the project teaches

- **Data cleaning**: handling missing values with group-wise imputation, removing duplicates, feature engineering (weekday, month, weekend flags)
- **Exploratory data analysis**: summary statistics, trend analysis, groupby aggregations, correlation analysis
- **Data visualization**: line charts, bar charts, pie charts, heatmaps with matplotlib/seaborn
- **Machine learning**: building a `scikit-learn` Pipeline with preprocessing (`OneHotEncoder` + `ColumnTransformer`) and a `RandomForestRegressor`, train/test splitting, evaluation metrics (MAE, RMSE, R²), and feature importance interpretation
- **Model persistence**: saving/loading trained models with `joblib` for reuse
- **Reporting**: turning results into a shareable, self-contained HTML dashboard

## Ideas to extend this project

- Predict `units_sold` instead of `sales_amount`
- Turn it into a classification problem (e.g. "will this order be discounted?")
- Add time-based features like a 7-day rolling average
- Compare additional models (Linear Regression, Gradient Boosting) against the Random Forest baseline
- Wrap the saved model in a small Flask/FastAPI app to serve live predictions
- Swap in your own real dataset — the pipeline generalizes to any tabular sales/business data with minor column renaming

## Requirements

- Python 3.9+
- See `requirements.txt` for package versions
