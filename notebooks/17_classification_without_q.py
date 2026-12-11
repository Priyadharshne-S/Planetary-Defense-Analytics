
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==========================================
# STEP 1: LOAD CLASSIFICATION DATA
# ==========================================

print("LOADING CLASSIFICATION DATASETS")

X_train = pd.read_csv(
    "data/processed/X_train_classification.csv"
)

X_test = pd.read_csv(
    "data/processed/X_test_classification.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train_classification.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test_classification.csv"
).squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# STEP 2: REMOVE q FEATURE
# ==========================================

print("\nREMOVING PERIHELION DISTANCE (q)")

X_train = X_train.drop(columns=["q"])
X_test = X_test.drop(columns=["q"])

print("Remaining features:", X_train.columns.tolist())

# ==========================================
# STEP 3: CREATE PREPROCESSING PIPELINE
# ==========================================

numeric_features = X_train.columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features)
    ]
)

# ==========================================
# STEP 4: CREATE EXTRA TREES MODEL
# ==========================================

print("\nCREATING EXTRA TREES CLASSIFIER")

classifier = ExtraTreesClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# ==========================================
# STEP 5: TRAIN MODEL
# ==========================================

print("\nTRAINING MODEL WITHOUT q")

model.fit(X_train, y_train)

print("Training completed!")

# ==========================================
# STEP 6: EVALUATE MODEL
# ==========================================

print("\nEVALUATING MODEL")

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

results = {
    "Model": "Extra Trees Without q",
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(
        y_test, predictions, pos_label="Y", zero_division=0
    ),
    "Recall": recall_score(
        y_test, predictions, pos_label="Y", zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, predictions, pos_label="Y", zero_division=0
    ),
    "ROC-AUC": roc_auc_score(
        (y_test == "Y").astype(int), probabilities
    )
}

print("\nCLASSIFICATION RESULTS WITHOUT q")

for metric, value in results.items():
    print(f"{metric}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["N", "Y"]
))

# ==========================================
# STEP 7: SAVE RESULTS
# ==========================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

pd.DataFrame([results]).to_csv(
    "data/processed/classification_without_q_results.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY!")

print("\nCLASSIFICATION WITHOUT q COMPLETED!")
