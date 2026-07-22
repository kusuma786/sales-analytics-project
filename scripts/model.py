"""
model.py
---------
Beginner-friendly machine learning step.

Goal: Predict a transaction's sales_amount from its other attributes
(category, region, segment, channel, units, price, discount, marketing spend).
This is a supervised regression problem - a great first ML project.

Run from the project root:
    python3 scripts/model.py
"""

import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ---------------------------------------------------------------
# 1. LOAD CLEANED DATA
# ---------------------------------------------------------------
df = pd.read_csv("data/sales_data_clean.csv")

# ---------------------------------------------------------------
# 2. DEFINE FEATURES & TARGET
# ---------------------------------------------------------------
# We predict sales_amount from features that would be known BEFORE
# the sale is finalized (i.e. no data leakage).
feature_cols_numeric = ["units_sold", "unit_price", "discount_pct", "marketing_spend"]
feature_cols_categorical = ["region", "category", "customer_segment", "channel", "is_weekend"]
target_col = "sales_amount"

X = df[feature_cols_numeric + feature_cols_categorical]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------
# 3. BUILD A PREPROCESSING + MODEL PIPELINE
# ---------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_categorical),
    ],
    remainder="passthrough",  # keep numeric columns as-is
)

model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100, max_depth=8, random_state=42, n_jobs=-1
    )),
])

# ---------------------------------------------------------------
# 4. TRAIN
# ---------------------------------------------------------------
print("Training RandomForestRegressor...")
model.fit(X_train, y_train)

# ---------------------------------------------------------------
# 5. EVALUATE
# ---------------------------------------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nModel performance on test set:")
print(f"  MAE  : ${mae:.2f}")
print(f"  RMSE : ${rmse:.2f}")
print(f"  R^2  : {r2:.3f}")

# ---------------------------------------------------------------
# 6. VISUALIZE PREDICTIONS VS ACTUAL
# ---------------------------------------------------------------
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.3, s=15, color="#2563eb")
lims = [0, max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual Sales Amount ($)")
plt.ylabel("Predicted Sales Amount ($)")
plt.title(f"Predicted vs Actual Sales (R² = {r2:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/prediction_vs_actual.png")
plt.close()

# ---------------------------------------------------------------
# 7. FEATURE IMPORTANCE
# ---------------------------------------------------------------
ohe = model.named_steps["preprocess"].named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(feature_cols_categorical)
all_feature_names = list(cat_feature_names) + feature_cols_numeric

importances = model.named_steps["regressor"].feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False).head(12)

plt.figure(figsize=(8, 6))
feat_imp.sort_values().plot(kind="barh", color="#16a34a")
plt.title("Top 12 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()

# ---------------------------------------------------------------
# 8. SAVE MODEL + METRICS
# ---------------------------------------------------------------
joblib.dump(model, "models/sales_prediction_model.joblib")

with open("outputs/model_metrics.json", "w") as f:
    json.dump({
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "r2": round(float(r2), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "top_features": feat_imp.head(5).to_dict(),
    }, f, indent=2)

print("\nModel saved -> models/sales_prediction_model.joblib")
print("Metrics saved -> outputs/model_metrics.json")

# ---------------------------------------------------------------
# 9. EXAMPLE: HOW TO USE THE SAVED MODEL LATER
# ---------------------------------------------------------------
print("\nExample prediction on a new transaction:")
example = pd.DataFrame([{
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
loaded_model = joblib.load("models/sales_prediction_model.joblib")
prediction = loaded_model.predict(example)[0]
print(f"Predicted sales amount: ${prediction:.2f}")
