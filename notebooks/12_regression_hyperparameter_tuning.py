
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ==========================================
# STEP 1: LOAD REGRESSION DATASETS
# ==========================================

print("LOADING REGRESSION DATASETS")

X_train = pd.read_csv("data/processed/X_train_regression.csv")
X_test = pd.read_csv("data/processed/X_test_regression.csv")

y_train = pd.read_csv(
    "data/processed/y_train_regression.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# ==========================================
# STEP 2: CREATE PREPROCESSING PIPELINE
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


# ==========================================
# STEP 3: CREATE GRADIENT BOOSTING PIPELINE
# ==========================================

print("\nCREATING GRADIENT BOOSTING PIPELINE")

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            random_state=42
        ))
    ]
)


# ==========================================
# STEP 4: DEFINE HYPERPARAMETER SEARCH SPACE
# ==========================================

parameter_grid = {
    "regressor__n_estimators": [50, 100],
    "regressor__learning_rate": [0.05, 0.1],
    "regressor__max_depth": [2, 3],
    "regressor__min_samples_leaf": [2, 4]
}


# ==========================================
# STEP 5: STRATIFIED? NO - REGRESSION CV
# ==========================================

cv_strategy = KFold(
    n_splits=2,
    shuffle=True,
    random_state=42
)


# ==========================================
# STEP 6: RANDOMIZED HYPERPARAMETER SEARCH
# ==========================================

print("\nSTARTING REGRESSION HYPERPARAMETER SEARCH")
print("Testing 3 parameter combinations with 2-fold CV.")

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=3,
    scoring="neg_root_mean_squared_error",
    cv=cv_strategy,
    verbose=2,
    random_state=42,
    n_jobs=1,
    refit=True
)

random_search.fit(X_train, y_train)

print("\nHYPERPARAMETER SEARCH COMPLETED!")

print("\nBEST PARAMETERS:")
print(random_search.best_params_)

print("\nBEST CROSS-VALIDATION RMSE:")
print(-random_search.best_score_)


# ==========================================
# STEP 7: EVALUATE ON TEST DATA
# ==========================================

print("\nEVALUATING TUNED MODEL ON TEST DATA")

best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

test_r2 = r2_score(y_test, y_pred)

test_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

test_mae = mean_absolute_error(
    y_test, y_pred
)

print("\nTUNED GRADIENT BOOSTING RESULTS")

print("R2 Score:", test_r2)
print("RMSE:", test_rmse, "km")
print("MAE:", test_mae, "km")


# ==========================================
# STEP 8: SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

results = pd.DataFrame({
    "Model": ["Tuned Gradient Boosting"],
    "R2 Score": [test_r2],
    "RMSE": [test_rmse],
    "MAE": [test_mae],
    "CV RMSE": [-random_search.best_score_]
})

results.to_csv(
    "data/processed/tuned_regression_results.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/tuned_diameter_regression_model.pkl"
)

print("\nTUNED REGRESSION MODEL SAVED SUCCESSFULLY!")
print("Model: models/tuned_diameter_regression_model.pkl")
print("Results: data/processed/tuned_regression_results.csv")

print("\nREGRESSION HYPERPARAMETER TUNING COMPLETED!")
