
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ==========================================
# STEP 1: CREATE OUTPUT FOLDER
# ==========================================

os.makedirs("visualizations", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ==========================================
# STEP 2: LOAD TRAINING FEATURE NAMES
# ==========================================

X_classification = pd.read_csv(
    "data/processed/X_train_classification.csv"
)

X_regression = pd.read_csv(
    "data/processed/X_train_regression.csv"
)

# ==========================================
# STEP 3: LOAD SELECTED MODELS
# ==========================================

print("LOADING SELECTED MODELS")

classification_model = joblib.load(
    "models/best_pha_classification_model.pkl"
)

regression_model = joblib.load(
    "models/best_diameter_regression_model.pkl"
)

print("Both models loaded successfully!")

# ==========================================
# STEP 4: EXTRACT FEATURE IMPORTANCE
# ==========================================

classification_estimator = classification_model.steps[-1][1]
regression_estimator = regression_model.steps[-1][1]

classification_importance = pd.DataFrame({
    "Feature": X_classification.columns,
    "Importance": classification_estimator.feature_importances_
}).sort_values("Importance", ascending=False)

regression_importance = pd.DataFrame({
    "Feature": X_regression.columns,
    "Importance": regression_estimator.feature_importances_
}).sort_values("Importance", ascending=False)

# ==========================================
# STEP 5: DISPLAY RESULTS
# ==========================================

print("\nPHA CLASSIFICATION FEATURE IMPORTANCE")
print(classification_importance.to_string(index=False))

print("\nDIAMETER REGRESSION FEATURE IMPORTANCE")
print(regression_importance.to_string(index=False))

# ==========================================
# STEP 6: SAVE RESULTS
# ==========================================

classification_importance.to_csv(
    "data/processed/classification_feature_importance.csv",
    index=False
)

regression_importance.to_csv(
    "data/processed/regression_feature_importance.csv",
    index=False
)

# ==========================================
# STEP 7: CREATE CLASSIFICATION CHART
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    classification_importance["Feature"],
    classification_importance["Importance"]
)

plt.gca().invert_yaxis()
plt.title("Feature Importance - PHA Classification")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "visualizations/classification_feature_importance.png",
    dpi=300
)

plt.show()

# ==========================================
# STEP 8: CREATE REGRESSION CHART
# ==========================================

plt.figure(figsize=(10, 6))

plt.barh(
    regression_importance["Feature"],
    regression_importance["Importance"]
)

plt.gca().invert_yaxis()
plt.title("Feature Importance - Diameter Regression")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "visualizations/regression_feature_importance.png",
    dpi=300
)

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
