"""
generate_data.py
-----------------
Creates a realistic synthetic retail sales dataset for the project.
Run this once to produce data/sales_data.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_DAYS = 730  # 2 years of daily data
START_DATE = datetime(2024, 1, 1)

regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Home & Garden", "Sports", "Beauty"]
segments = ["Regular", "Premium", "New Customer"]
channels = ["Online", "In-Store"]

rows = []
for day in range(N_DAYS):
    date = START_DATE + timedelta(days=day)
    month = date.month
    weekday = date.weekday()  # 0=Mon

    # Seasonality: higher sales in Nov/Dec (holidays) and weekends
    seasonal_factor = 1.4 if month in (11, 12) else (1.15 if month in (6, 7) else 1.0)
    weekend_factor = 1.25 if weekday >= 5 else 1.0

    # Number of transactions per day varies
    n_transactions = np.random.poisson(lam=18 * seasonal_factor * weekend_factor)

    for _ in range(n_transactions):
        region = np.random.choice(regions, p=[0.3, 0.25, 0.25, 0.2])
        category = np.random.choice(
            categories, p=[0.28, 0.22, 0.2, 0.15, 0.15]
        )
        segment = np.random.choice(segments, p=[0.55, 0.25, 0.2])
        channel = np.random.choice(channels, p=[0.62, 0.38])

        base_price = {
            "Electronics": 220,
            "Clothing": 55,
            "Home & Garden": 90,
            "Sports": 70,
            "Beauty": 40,
        }[category]

        units = max(1, int(np.random.gamma(shape=2.0, scale=1.3)))
        unit_price = max(5, np.random.normal(base_price, base_price * 0.25))

        # Premium customers spend more, new customers spend less on average
        segment_mult = {"Regular": 1.0, "Premium": 1.35, "New Customer": 0.8}[segment]

        # Marketing spend influences that day's sales slightly (for ML target realism)
        marketing_spend = max(0, np.random.normal(500 * seasonal_factor, 150))

        discount_pct = np.random.choice([0, 0, 0, 5, 10, 15, 20], p=[0.45,0.1,0.05,0.15,0.1,0.1,0.05])
        gross_amount = units * unit_price * segment_mult
        sales_amount = round(gross_amount * (1 - discount_pct / 100), 2)

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "region": region,
            "category": category,
            "customer_segment": segment,
            "channel": channel,
            "units_sold": units,
            "unit_price": round(unit_price, 2),
            "discount_pct": discount_pct,
            "marketing_spend": round(marketing_spend, 2),
            "sales_amount": sales_amount,
        })

df = pd.DataFrame(rows)

# Introduce a small amount of realistic messiness (missing values, duplicates)
# so the beginner project includes a genuine data-cleaning step.
missing_idx = df.sample(frac=0.01, random_state=1).index
df.loc[missing_idx, "unit_price"] = np.nan

dup_rows = df.sample(frac=0.005, random_state=2)
df = pd.concat([df, dup_rows], ignore_index=True)

df.to_csv("data/sales_data.csv", index=False)
print(f"Generated {len(df)} rows -> data/sales_data.csv")
