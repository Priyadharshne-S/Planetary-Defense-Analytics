
import pandas as pd
import os

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("LOADING CLASSIFICATION DATASETS")

X_train = pd.read_csv("data/processed/X_train_classification.csv")
X_test = pd.read_csv("data/processed/X_test_classification.csv")

y_train = pd.read_csv(
    "data/processed/y_train_classification.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test_classification.csv"
).squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# CREATE PREPROCESSING PIPELINE
# ==========================================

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

# ==========================================
# CREATE UNBALANCED BASELINE MODEL
# ==========================================

print("\nCREATING UNBALANCED LOGISTIC REGRESSION")

baseline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight=None,
            max_iter=1000,
            random_state=42
        ))
    ]
)

# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTRAINING BASELINE MODEL...")

baseline_model.fit(X_train, y_train)

print("BASELINE MODEL TRAINED SUCCESSFULLY!")

# ==========================================
# EVALUATE MODEL
# ==========================================

y_pred = baseline_model.predict(X_test)

positive_class_index = list(
    baseline_model.classes_
).index("Y")

y_prob = baseline_model.predict_proba(X_test)[
    :, positive_class_index
]

baseline_results = {
    "Model": "Logistic Regression - Unbalanced",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    ),
    "ROC-AUC": roc_auc_score(
        (y_test == "Y").astype(int), y_prob
    )
}

print("\nUNBALANCED BASELINE RESULTS")

for metric, value in baseline_results.items():
    print(f"{metric}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred, labels=["N", "Y"]))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    labels=["N", "Y"],
    zero_division=0
))

# ==========================================
# SAVE BASELINE RESULTS
# ==========================================

os.makedirs("data/processed", exist_ok=True)

pd.DataFrame([baseline_results]).to_csv(
    "data/processed/unbalanced_logistic_baseline.csv",
    index=False
)

print("\nBASELINE RESULTS SAVED SUCCESSFULLY!")
