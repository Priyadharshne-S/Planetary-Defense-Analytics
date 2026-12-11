
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import joblib
import os

print("All classification libraries imported successfully!")


# ==========================================
# STEP 3: LOAD CLASSIFICATION DATASETS
# ==========================================

print("\nLOADING CLASSIFICATION DATASETS")

X_train = pd.read_csv("data/processed/X_train_classification.csv")
X_test = pd.read_csv("data/processed/X_test_classification.csv")

y_train = pd.read_csv("data/processed/y_train_classification.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test_classification.csv").squeeze()

print("\nTraining features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)

print("\nTraining target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nCLASSIFICATION DATASETS LOADED SUCCESSFULLY!")


# ==========================================
# STEP 4: CHECK CLASSIFICATION FEATURES
# ==========================================

print("\nCLASSIFICATION FEATURE INFORMATION")

print("\nFeature data types:")
print(X_train.dtypes)

print("\nMissing values in training features:")
print(X_train.isnull().sum())

print("\nMissing values in testing features:")
print(X_test.isnull().sum())

print("\nInfinite values in training features:")
print(np.isinf(X_train).sum())

print("\nInfinite values in testing features:")
print(np.isinf(X_test).sum())

print("\nFEATURE CHECK COMPLETED!")


# ==========================================
# STEP 5: CREATE PREPROCESSING PIPELINE
# ==========================================

print("\nCREATING PREPROCESSING PIPELINE")

numeric_features = X_train.columns.tolist()

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features)
    ]
)

print("\nNumerical features:", numeric_features)

print("\nPreprocessing pipeline created successfully!")


# ==========================================
# STEP 6: LOGISTIC REGRESSION MODEL
# ==========================================

print("\nCREATING LOGISTIC REGRESSION MODEL")

logistic_model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]
)

print("\nLogistic Regression pipeline created successfully!")


# ==========================================
# STEP 7: TRAIN LOGISTIC REGRESSION
# ==========================================

print("\nTRAINING LOGISTIC REGRESSION MODEL...")

logistic_model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY!")


# ==========================================
# STEP 8: EVALUATE LOGISTIC REGRESSION
# ==========================================

print("\nEVALUATING LOGISTIC REGRESSION MODEL")

y_pred_logistic = logistic_model.predict(X_test)

y_prob_logistic = logistic_model.predict_proba(X_test)[:, 1]

print("\nLOGISTIC REGRESSION RESULTS")

print("Accuracy:", accuracy_score(y_test, y_pred_logistic))

print("Precision:", precision_score(
    y_test, y_pred_logistic, pos_label="Y", zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred_logistic, pos_label="Y", zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_pred_logistic, pos_label="Y", zero_division=0
))

print("ROC-AUC:", roc_auc_score(
    (y_test == "Y").astype(int), y_prob_logistic
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred_logistic, labels=["N", "Y"]))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test, y_pred_logistic, labels=["N", "Y"], zero_division=0
))

print("\nLOGISTIC REGRESSION EVALUATION COMPLETED!")


# ==========================================
# STEP 9: RANDOM FOREST CLASSIFIER
# ==========================================

print("\nCREATING RANDOM FOREST MODEL")

random_forest_model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

print("\nRandom Forest pipeline created successfully!")

# Train the model
print("\nTRAINING RANDOM FOREST MODEL...")

random_forest_model.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL TRAINED SUCCESSFULLY!")


# ==========================================
# STEP 10: EVALUATE RANDOM FOREST
# ==========================================

print("\nEVALUATING RANDOM FOREST MODEL")

y_pred_rf = random_forest_model.predict(X_test)

y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]

print("\nRANDOM FOREST RESULTS")

print("Accuracy:", accuracy_score(y_test, y_pred_rf))

print("Precision:", precision_score(
    y_test, y_pred_rf, pos_label="Y", zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred_rf, pos_label="Y", zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_pred_rf, pos_label="Y", zero_division=0
))

print("ROC-AUC:", roc_auc_score(
    (y_test == "Y").astype(int), y_prob_rf
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred_rf, labels=["N", "Y"]))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test, y_pred_rf, labels=["N", "Y"], zero_division=0
))

print("\nRANDOM FOREST EVALUATION COMPLETED!")



# ==========================================
# STEP 11: EXTRA TREES CLASSIFIER
# ==========================================

print("\nCREATING EXTRA TREES MODEL")

extra_trees_model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", ExtraTreesClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

print("\nExtra Trees pipeline created successfully!")

# Train the model
print("\nTRAINING EXTRA TREES MODEL...")

extra_trees_model.fit(X_train, y_train)

print("\nEXTRA TREES MODEL TRAINED SUCCESSFULLY!")


# ==========================================
# STEP 12: EVALUATE EXTRA TREES
# ==========================================

print("\nEVALUATING EXTRA TREES MODEL")

y_pred_et = extra_trees_model.predict(X_test)

y_prob_et = extra_trees_model.predict_proba(X_test)[:, 1]

print("\nEXTRA TREES RESULTS")

print("Accuracy:", accuracy_score(y_test, y_pred_et))

print("Precision:", precision_score(
    y_test, y_pred_et, pos_label="Y", zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred_et, pos_label="Y", zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_pred_et, pos_label="Y", zero_division=0
))

print("ROC-AUC:", roc_auc_score(
    (y_test == "Y").astype(int), y_prob_et
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred_et, labels=["N", "Y"]))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test, y_pred_et, labels=["N", "Y"], zero_division=0
))

print("\nEXTRA TREES EVALUATION COMPLETED!")


# ==========================================
# STEP 13: LOGISTIC REGRESSION WITH SMOTE
# ==========================================

print("\nCREATING LOGISTIC REGRESSION + SMOTE MODEL")

smote_logistic_model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(
            random_state=42,
            sampling_strategy=0.2
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]
)

print("\nLogistic Regression + SMOTE pipeline created successfully!")


# ==========================================
# STEP 14: TRAIN LOGISTIC REGRESSION + SMOTE
# ==========================================

print("\nTRAINING LOGISTIC REGRESSION + SMOTE MODEL...")

smote_logistic_model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION + SMOTE MODEL TRAINED SUCCESSFULLY!")


# ==========================================
# STEP 15: EVALUATE LOGISTIC REGRESSION + SMOTE
# ==========================================

print("\nEVALUATING LOGISTIC REGRESSION + SMOTE MODEL")

y_pred_smote = smote_logistic_model.predict(X_test)

y_prob_smote = smote_logistic_model.predict_proba(X_test)[:, 1]

print("\nLOGISTIC REGRESSION + SMOTE RESULTS")

print("Accuracy:", accuracy_score(y_test, y_pred_smote))
print("Precision:", precision_score(y_test, y_pred_smote, pos_label="Y"))
print("Recall:", recall_score(y_test, y_pred_smote, pos_label="Y"))
print("F1 Score:", f1_score(y_test, y_pred_smote, pos_label="Y"))

print(
    "ROC-AUC:",
    roc_auc_score((y_test == "Y").astype(int), y_prob_smote)
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred_smote, labels=["N", "Y"]))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_smote))

print("\nLOGISTIC REGRESSION + SMOTE EVALUATION COMPLETED!")


# ==========================================
# STEP 16: CLASSIFICATION MODEL COMPARISON
# ==========================================

print("\nCLASSIFICATION MODEL COMPARISON")

comparison_data = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Extra Trees",
        "Logistic Regression + SMOTE"
    ],
    "Accuracy": [
        0.986384, 0.996692, 0.997906, 0.990907
    ],
    "Precision": [
        0.139104, 0.396620, 0.518519, 0.194523
    ],
    "Recall": [
        1.000000, 0.966102, 0.677966, 0.997579
    ],
    "F1 Score": [
        0.244234, 0.562368, 0.587618, 0.325563
    ],
    "ROC-AUC": [
        0.996722, 0.998842, 0.998572, 0.996787
    ]
}

comparison_df = pd.DataFrame(comparison_data)

print("\n", comparison_df.round(4))

# Save comparison results
os.makedirs("data/processed", exist_ok=True)

comparison_df.to_csv(
    "data/processed/classification_model_comparison.csv",
    index=False
)

print("\nCLASSIFICATION MODEL COMPARISON SAVED SUCCESSFULLY!")


# ==========================================
# STEP 17: VERIFY XGBOOST
# ==========================================

import xgboost as xgb

print("\nXGBOOST VERSION:")
print(xgb.__version__)

print("\nXGBOOST IMPORTED SUCCESSFULLY!")


# ==========================================
# STEP 18A: ENCODE TARGET FOR XGBOOST
# ==========================================

y_train_xgb = y_train.map({"N": 0, "Y": 1})
y_test_xgb = y_test.map({"N": 0, "Y": 1})

print("\nXGBOOST TARGET ENCODING")

print("Training target distribution:")
print(y_train_xgb.value_counts())

print("\nTesting target distribution:")
print(y_test_xgb.value_counts())

print("\nTARGET ENCODING COMPLETED!")


# ==========================================
# STEP 18: CREATE XGBOOST CLASSIFIER
# ==========================================

from xgboost import XGBClassifier

print("\nCREATING XGBOOST CLASSIFIER")

# Calculate class imbalance ratio
scale_pos_weight = (
    (y_train == "N").sum() /
    (y_train == "Y").sum()
)

print("\nScale Positive Weight:", scale_pos_weight)

xgboost_model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

print("\nXGBOOST CLASSIFIER CREATED SUCCESSFULLY!")

# ==========================================
# STEP 19: TRAIN XGBOOST CLASSIFIER
# ==========================================

print("\nTRAINING XGBOOST CLASSIFIER...")

xgboost_model.fit(X_train, y_train_xgb)

print("\nXGBOOST CLASSIFIER TRAINED SUCCESSFULLY!")


# ==========================================
# STEP 19: EVALUATE XGBOOST CLASSIFIER
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("\nEVALUATING XGBOOST CLASSIFIER")

# Predictions
y_pred_xgb = xgboost_model.predict(X_test)

# Prediction probabilities
y_prob_xgb = xgboost_model.predict_proba(X_test)[:, 1]

# Evaluation metrics
xgb_accuracy = accuracy_score(y_test_xgb, y_pred_xgb)
xgb_precision = precision_score(y_test_xgb, y_pred_xgb)
xgb_recall = recall_score(y_test_xgb, y_pred_xgb)
xgb_f1 = f1_score(y_test_xgb, y_pred_xgb)
xgb_roc_auc = roc_auc_score(y_test_xgb, y_prob_xgb)

print("\nXGBOOST CLASSIFICATION RESULTS")
print("Accuracy:", xgb_accuracy)
print("Precision:", xgb_precision)
print("Recall:", xgb_recall)
print("F1 Score:", xgb_f1)
print("ROC-AUC:", xgb_roc_auc)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test_xgb, y_pred_xgb))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test_xgb,
    y_pred_xgb,
    target_names=["N - Not Hazardous", "Y - Potentially Hazardous"]
))

print("\nXGBOOST EVALUATION COMPLETED!")


# ==========================================
# STEP 20: UPDATE CLASSIFICATION COMPARISON
# ==========================================

xgb_result = pd.DataFrame([{
    "Model": "XGBoost",
    "Accuracy": xgb_accuracy,
    "Precision": xgb_precision,
    "Recall": xgb_recall,
    "F1 Score": xgb_f1,
    "ROC-AUC": xgb_roc_auc
}])

comparison_df = pd.concat(
    [comparison_df, xgb_result],
    ignore_index=True
)

comparison_df.to_csv(
    "data/processed/classification_model_comparison.csv",
    index=False
)

print("\nUPDATED CLASSIFICATION MODEL COMPARISON")
print(comparison_df.round(4))

print("\nCOMPARISON TABLE SAVED SUCCESSFULLY!")


# ==========================================
# STEP 20: UPDATE CLASSIFICATION COMPARISON
# ==========================================

xgb_result = pd.DataFrame([{
    "Model": "XGBoost",
    "Accuracy": xgb_accuracy,
    "Precision": xgb_precision,
    "Recall": xgb_recall,
    "F1 Score": xgb_f1,
    "ROC-AUC": xgb_roc_auc
}])

comparison_df = pd.concat(
    [comparison_df, xgb_result],
    ignore_index=True
)

comparison_df.to_csv(
    "data/processed/classification_model_comparison.csv",
    index=False
)

print("\nUPDATED CLASSIFICATION MODEL COMPARISON")
print(comparison_df.round(4))

print("\nCOMPARISON TABLE SAVED SUCCESSFULLY!")


# ==========================================
# STEP 22: SAVE BEST CLASSIFICATION MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    extra_trees_model,
    "models/best_pha_classification_model.pkl"
)

print("\nBEST CLASSIFICATION MODEL SAVED!")
print("Model: Extra Trees")
print("Location: models/best_pha_classification_model.pkl")
