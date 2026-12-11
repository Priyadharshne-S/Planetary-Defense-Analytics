
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error, make_scorer

# ==========================================
# STEP 1: LOAD REGRESSION TEST DATA
# ==========================================

print("LOADING REGRESSION TEST DATA")

X_test = pd.read_csv(
    "data/processed/X_test_regression.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

print("Test data shape:", X_test.shape)

# ==========================================
# STEP 2: LOAD SELECTED REGRESSION MODEL
# ==========================================

print("\nLOADING GRADIENT BOOSTING MODEL")

model = joblib.load(
    "models/best_diameter_regression_model.pkl"
)

print("Model loaded successfully!")

# ==========================================
# STEP 3: CALCULATE PERMUTATION IMPORTANCE
# ==========================================

print("\nCALCULATING PERMUTATION IMPORTANCE")

# Negative RMSE is used because sklearn
# maximizes scoring values.

rmse_scorer = make_scorer(
    root_mean_squared_error,
    greater_is_better=False
)

importance_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=rmse_scorer,
    n_repeats=3,
    random_state=42,
    n_jobs=1
)

# ==========================================
# STEP 4: CREATE IMPORTANCE TABLE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance Mean": importance_result.importances_mean,
    "Importance Std": importance_result.importances_std
})

importance_df = importance_df.sort_values(
    "Importance Mean",
    ascending=False
)

print("\nREGRESSION PERMUTATION IMPORTANCE")
print(importance_df.to_string(index=False))

# ==========================================
# STEP 5: SAVE RESULTS
# ==========================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

importance_df.to_csv(
    "data/processed/regression_permutation_importance.csv",
    index=False
)

# ==========================================
# STEP 6: CREATE VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance Mean"],
    xerr=importance_df["Importance Std"]
)

plt.gca().invert_yaxis()

plt.title("Permutation Importance - Diameter Regression")
plt.xlabel("Increase in RMSE (km)")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    "visualizations/regression_permutation_importance.png",
    dpi=300
)

plt.show()

print("\nREGRESSION PERMUTATION IMPORTANCE COMPLETED!")
