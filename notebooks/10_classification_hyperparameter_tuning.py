
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    make_scorer
)

print("LOADING CLASSIFICATION DATASETS")

# Load prepared training and testing datasets
X_train = pd.read_csv("data/processed/X_train_classification.csv")
X_test = pd.read_csv("data/processed/X_test_classification.csv")

y_train = pd.read_csv("data/processed/y_train_classification.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test_classification.csv").squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Preprocessing pipeline
numeric_features = X_train.columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        )
    ]
)

# Random Forest pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1
    ))
])


# Hyperparameter search space - reduced for faster execution
parameter_grid = {
    "classifier__n_estimators": [50],
    "classifier__max_depth": [15, 20],
    "classifier__min_samples_split": [5, 10],
    "classifier__min_samples_leaf": [2, 4],
    "classifier__max_features": ["sqrt", "log2"]
}

# Stratified cross-validation - reduced to 2 folds
cv_strategy = StratifiedKFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)

# Randomized search - 3 combinations instead of 10
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=3,
    scoring=make_scorer(f1_score, pos_label="Y"),
    cv=cv_strategy,
    verbose=2,
    random_state=42,
    n_jobs=1,
    refit=True
)


print("\nSTARTING RANDOMIZED HYPERPARAMETER SEARCH...")
print("This may take some time because the dataset is large.")

# Fit using training data only
random_search.fit(X_train, y_train)

print("\nHYPERPARAMETER SEARCH COMPLETED!")

print("\nBEST PARAMETERS:")
print(random_search.best_params_)

print("\nBEST CROSS-VALIDATION F1 SCORE:")
print(random_search.best_score_)

# Evaluate the selected pipeline once on the held-out test set
best_model = random_search.best_estimator_

print("\nEVALUATING ON TEST DATA")

y_pred = best_model.predict(X_test)
y_probability = best_model.predict_proba(X_test)[:, 1]

results = {
    "Model": "Tuned Random Forest",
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

    "ROC-AUC": roc_auc_score(y_test, y_probability)
    }

print("\nTUNED RANDOM FOREST RESULTS")

for metric, value in results.items():
    print(f"{metric}: {value}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

# Save results and tuned model
os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

joblib.dump(
    best_model,
    "models/tuned_pha_classification_model.pkl"
)

pd.DataFrame([results]).to_csv(
    "data/processed/tuned_classification_results.csv",
    index=False
)

print("\nTUNED MODEL SAVED SUCCESSFULLY!")
print("Model: models/tuned_pha_classification_model.pkl")
print("Results: data/processed/tuned_classification_results.csv")
