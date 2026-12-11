
import os
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor

# ==========================================
# STEP 1: LOAD TRAINING DATASETS
# ==========================================

print("LOADING TRAINING DATASETS")

X_train_classification = pd.read_csv(
    "data/processed/X_train_classification.csv"
)

y_train_classification = pd.read_csv(
    "data/processed/y_train_classification.csv"
).squeeze()

X_train_regression = pd.read_csv(
    "data/processed/X_train_regression.csv"
)

y_train_regression = pd.read_csv(
    "data/processed/y_train_regression.csv"
).squeeze()

print("Classification:", X_train_classification.shape)
print("Regression:", X_train_regression.shape)

os.makedirs("data/processed", exist_ok=True)

# ==========================================
# STEP 2: CLASSIFICATION FEATURE SELECTION
# ==========================================

print("\nCLASSIFICATION FEATURE SELECTION")

classification_estimator = ExtraTreesClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

classification_selector = SelectFromModel(
    estimator=classification_estimator,
    threshold="mean"
)

classification_selector.fit(
    X_train_classification,
    y_train_classification
)

classification_selected_features = (
    X_train_classification.columns[
        classification_selector.get_support()
    ].tolist()
)

print("\nOriginal classification features:")
print(list(X_train_classification.columns))

print("\nSelected classification features:")
print(classification_selected_features)

print(
    "\nNumber of selected classification features:",
    len(classification_selected_features)
)

# Save selected feature names
pd.DataFrame({
    "Selected Feature": classification_selected_features
}).to_csv(
    "data/processed/selected_classification_features.csv",
    index=False
)


# ==========================================
# STEP 3: REGRESSION FEATURE SELECTION
# ==========================================

print("\nREGRESSION FEATURE SELECTION")

# Handle missing values using training data only
regression_imputer = SimpleImputer(strategy="median")

X_regression_imputed = pd.DataFrame(
    regression_imputer.fit_transform(X_train_regression),
    columns=X_train_regression.columns
)

print(
    "\nMissing values after imputation:",
    X_regression_imputed.isnull().sum().sum()
)

regression_estimator = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    min_samples_leaf=2,
    random_state=42
)

regression_selector = SelectFromModel(
    estimator=regression_estimator,
    threshold="mean"
)

regression_selector.fit(
    X_regression_imputed,
    y_train_regression
)

regression_selected_features = (
    X_regression_imputed.columns[
        regression_selector.get_support()
    ].tolist()
)

print("\nOriginal regression features:")
print(list(X_train_regression.columns))

print("\nSelected regression features:")
print(regression_selected_features)

print(
    "\nNumber of selected regression features:",
    len(regression_selected_features)
)

pd.DataFrame({
    "Selected Feature": regression_selected_features
}).to_csv(
    "data/processed/selected_regression_features.csv",
    index=False
)


# ==========================================
# STEP 4: SUMMARY
# ==========================================

print("\nFEATURE SELECTION SUMMARY")

print(
    "Classification:",
    len(X_train_classification.columns),
    "original features ->",
    len(classification_selected_features),
    "selected features"
)

print(
    "Regression:",
    len(X_train_regression.columns),
    "original features ->",
    len(regression_selected_features),
    "selected features"
)

print("\nFEATURE SELECTION COMPLETED!")
