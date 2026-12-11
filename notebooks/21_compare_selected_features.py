
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# ==========================================
# STEP 1: LOAD TRAINING AND TEST DATA
# ==========================================

print("LOADING CLASSIFICATION DATASETS")

X_train_classification = pd.read_csv(
    "data/processed/X_train_classification.csv"
)

X_test_classification = pd.read_csv(
    "data/processed/X_test_classification.csv"
)

y_train_classification = pd.read_csv(
    "data/processed/y_train_classification.csv"
).squeeze()

y_test_classification = pd.read_csv(
    "data/processed/y_test_classification.csv"
).squeeze()

print("Classification training:", X_train_classification.shape)
print("Classification testing:", X_test_classification.shape)

print("\nLOADING REGRESSION DATASETS")

X_train_regression = pd.read_csv(
    "data/processed/X_train_regression.csv"
)

X_test_regression = pd.read_csv(
    "data/processed/X_test_regression.csv"
)

y_train_regression = pd.read_csv(
    "data/processed/y_train_regression.csv"
).squeeze()

y_test_regression = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

print("Regression training:", X_train_regression.shape)
print("Regression testing:", X_test_regression.shape)

# ==========================================
# STEP 2: LOAD SELECTED FEATURE NAMES
# ==========================================

classification_selected_features = pd.read_csv(
    "data/processed/selected_classification_features.csv"
)["Selected Feature"].tolist()

regression_selected_features = pd.read_csv(
    "data/processed/selected_regression_features.csv"
)["Selected Feature"].tolist()

print("\nSELECTED FEATURES")

print("Classification:", classification_selected_features)
print("Regression:", regression_selected_features)

# ==========================================
# STEP 3: CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("data/processed", exist_ok=True)

print("\nDATASETS LOADED SUCCESSFULLY!")


# ==========================================
# STEP 4: FAIR CLASSIFICATION MODEL COMPARISON
# ==========================================

print("\n" + "=" * 55)
print("FAIR CLASSIFICATION MODEL COMPARISON")
print("=" * 55)

classification_results = []


def train_classification_pipeline(features):

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, features)
        ]
    )

    classifier_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", ExtraTreesClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    return classifier_pipeline


# ------------------------------------------
# MODEL 1: ALL FEATURES
# ------------------------------------------

print("\nTRAINING MODEL WITH ALL FEATURES")

all_features = X_train_classification.columns.tolist()

full_classifier = train_classification_pipeline(
    all_features
)

full_classifier.fit(
    X_train_classification,
    y_train_classification
)

full_predictions = full_classifier.predict(
    X_test_classification
)

full_probabilities = full_classifier.predict_proba(
    X_test_classification
)

positive_index = list(
    full_classifier.classes_
).index("Y")

full_roc_auc = roc_auc_score(
    y_test_classification,
    full_probabilities[:, positive_index]
)

classification_results.append({
    "Model": "Extra Trees - All Features",
    "Feature Count": len(all_features),
    "Accuracy": accuracy_score(
        y_test_classification, full_predictions
    ),
    "Precision": precision_score(
        y_test_classification, full_predictions,
        pos_label="Y", zero_division=0
    ),
    "Recall": recall_score(
        y_test_classification, full_predictions,
        pos_label="Y", zero_division=0
    ),
    "F1 Score": f1_score(
        y_test_classification, full_predictions,
        pos_label="Y", zero_division=0
    ),
    "ROC-AUC": full_roc_auc
})


# ------------------------------------------
# MODEL 2: SELECTED FEATURES
# ------------------------------------------

print("\nTRAINING MODEL WITH SELECTED FEATURES")

X_train_class_selected = X_train_classification[
    classification_selected_features
]

X_test_class_selected = X_test_classification[
    classification_selected_features
]

selected_classifier = train_classification_pipeline(
    classification_selected_features
)

selected_classifier.fit(
    X_train_class_selected,
    y_train_classification
)

selected_predictions = selected_classifier.predict(
    X_test_class_selected
)

selected_probabilities = selected_classifier.predict_proba(
    X_test_class_selected
)

selected_positive_index = list(
    selected_classifier.classes_
).index("Y")

selected_roc_auc = roc_auc_score(
    y_test_classification,
    selected_probabilities[:, selected_positive_index]
)

classification_results.append({
    "Model": "Extra Trees - Selected Features",
    "Feature Count": len(classification_selected_features),
    "Accuracy": accuracy_score(
        y_test_classification, selected_predictions
    ),
    "Precision": precision_score(
        y_test_classification, selected_predictions,
        pos_label="Y", zero_division=0
    ),
    "Recall": recall_score(
        y_test_classification, selected_predictions,
        pos_label="Y", zero_division=0
    ),
    "F1 Score": f1_score(
        y_test_classification, selected_predictions,
        pos_label="Y", zero_division=0
    ),
    "ROC-AUC": selected_roc_auc
})


# ------------------------------------------
# DISPLAY RESULTS
# ------------------------------------------

classification_comparison = pd.DataFrame(
    classification_results
)

print("\nFAIR CLASSIFICATION COMPARISON RESULTS")

print(
    classification_comparison.to_string(index=False)
)

classification_comparison.to_csv(
    "data/processed/selected_classification_comparison.csv",
    index=False
)

print("\nCLASSIFICATION COMPARISON SAVED!")


# ==========================================
# STEP 5: REGRESSION MODEL COMPARISON
# ==========================================

print("\n" + "=" * 55)
print("REGRESSION MODEL COMPARISON")
print("=" * 55)

regression_results = []

# ------------------------------------------
# HANDLE MISSING VALUES
# ------------------------------------------

regression_imputer = SimpleImputer(strategy="median")

X_train_reg_full = pd.DataFrame(
    regression_imputer.fit_transform(X_train_regression),
    columns=X_train_regression.columns
)

X_test_reg_full = pd.DataFrame(
    regression_imputer.transform(X_test_regression),
    columns=X_test_regression.columns
)

# ------------------------------------------
# MODEL 1: ALL REGRESSION FEATURES
# ------------------------------------------

print("\nTRAINING REGRESSION MODEL WITH ALL FEATURES")

full_regressor = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    min_samples_leaf=2,
    random_state=42
)

full_regressor.fit(
    X_train_reg_full,
    y_train_regression
)

full_reg_predictions = full_regressor.predict(
    X_test_reg_full
)

full_reg_rmse = np.sqrt(
    mean_squared_error(
        y_test_regression,
        full_reg_predictions
    )
)

regression_results.append({
    "Model": "Gradient Boosting - All Features",
    "Feature Count": X_train_regression.shape[1],
    "R2": r2_score(
        y_test_regression,
        full_reg_predictions
    ),
    "RMSE": full_reg_rmse,
    "MAE": mean_absolute_error(
        y_test_regression,
        full_reg_predictions
    )
})

# ------------------------------------------
# MODEL 2: SELECTED REGRESSION FEATURES
# ------------------------------------------

print("\nTRAINING REGRESSION MODEL WITH SELECTED FEATURES")

X_train_reg_selected = X_train_reg_full[
    regression_selected_features
]

X_test_reg_selected = X_test_reg_full[
    regression_selected_features
]

selected_regressor = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    min_samples_leaf=2,
    random_state=42
)

selected_regressor.fit(
    X_train_reg_selected,
    y_train_regression
)

selected_reg_predictions = selected_regressor.predict(
    X_test_reg_selected
)

selected_reg_rmse = np.sqrt(
    mean_squared_error(
        y_test_regression,
        selected_reg_predictions
    )
)

regression_results.append({
    "Model": "Gradient Boosting - Selected Features",
    "Feature Count": len(regression_selected_features),
    "R2": r2_score(
        y_test_regression,
        selected_reg_predictions
    ),
    "RMSE": selected_reg_rmse,
    "MAE": mean_absolute_error(
        y_test_regression,
        selected_reg_predictions
    )
})

# ------------------------------------------
# DISPLAY REGRESSION RESULTS
# ------------------------------------------

regression_comparison = pd.DataFrame(
    regression_results
)

print("\nREGRESSION COMPARISON RESULTS")

print(
    regression_comparison.to_string(index=False)
)

regression_comparison.to_csv(
    "data/processed/selected_regression_comparison.csv",
    index=False
)

print("\nREGRESSION COMPARISON SAVED!")

# ==========================================
# STEP 6: FINAL COMPARISON SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("FEATURE SELECTION ANALYSIS COMPLETED")
print("=" * 55)

print("\nClassification results:")
print(classification_comparison.to_string(index=False))

print("\nRegression results:")
print(regression_comparison.to_string(index=False))

