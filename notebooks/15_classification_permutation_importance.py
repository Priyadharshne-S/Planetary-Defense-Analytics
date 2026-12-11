
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

# ==========================================
# STEP 1: LOAD TEST DATA
# ==========================================

print("LOADING CLASSIFICATION TEST DATA")

X_test = pd.read_csv(
    "data/processed/X_test_classification.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_classification.csv"
).squeeze()

print("Test data:", X_test.shape)

# ==========================================
# STEP 2: LOAD SELECTED MODEL
# ==========================================

print("\nLOADING EXTRA TREES CLASSIFIER")

model = joblib.load(
    "models/best_pha_classification_model.pkl"
)

print("Model loaded successfully!")

# ==========================================
# STEP 3: CALCULATE PERMUTATION IMPORTANCE
# ==========================================

print("\nCALCULATING PERMUTATION IMPORTANCE")

scorer = make_scorer(
    f1_score,
    pos_label="Y"
)

importance_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=scorer,
    n_repeats=3,
    random_state=42,
    n_jobs=1
)

# ==========================================
# STEP 4: CREATE RESULTS TABLE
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

print("\nCLASSIFICATION PERMUTATION IMPORTANCE")
print(importance_df.to_string(index=False))

# ==========================================
# STEP 5: SAVE RESULTS
# ==========================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

importance_df.to_csv(
    "data/processed/classification_permutation_importance.csv",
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

plt.title("Permutation Importance - PHA Classification")
plt.xlabel("Decrease in F1 Score")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    "visualizations/classification_permutation_importance.png",
    dpi=300
)

plt.show()

print("\nCLASSIFICATION PERMUTATION IMPORTANCE COMPLETED!")
