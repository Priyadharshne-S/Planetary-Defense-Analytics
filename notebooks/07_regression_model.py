import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib
import os

print("All regression libraries imported successfully!")

# ==========================================
# STEP 2: LOAD REGRESSION DATASETS
# ==========================================

print("\nLOADING REGRESSION DATASETS")

X_train = pd.read_csv(
    "data/processed/X_train_regression.csv"
)

X_test = pd.read_csv(
    "data/processed/X_test_regression.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train_regression.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

print("\nTraining features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)

print("\nTraining target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)

print("\nFirst 5 training records:")
print(X_train.head())

print("\nFirst 5 target values:")
print(y_train.head())

print("\nREGRESSION DATASETS LOADED SUCCESSFULLY!")

# ==========================================
# STEP 3: REGRESSION DATA QUALITY CHECK
# ==========================================

print("\nREGRESSION DATA QUALITY CHECK")

print("\nTraining feature missing values:")
print(X_train.isnull().sum())

print("\nTesting feature missing values:")
print(X_test.isnull().sum())

print("\nTraining target missing values:")
print(y_train.isnull().sum())

print("\nTesting target missing values:")
print(y_test.isnull().sum())

print("\nInfinite values in training features:")
print(np.isinf(X_train).sum())

print("\nInfinite values in testing features:")
print(np.isinf(X_test).sum())

print("\nDIAMETER TARGET STATISTICS:")
print(y_train.describe())

print("\nREGRESSION DATA QUALITY CHECK COMPLETED!")

# ==========================================
# STEP 4: CREATE PREPROCESSING PIPELINE
# ==========================================

print("\nCREATING REGRESSION PREPROCESSING PIPELINE")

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

print("\nRegression preprocessing pipeline created successfully!")
# ==========================================
# STEP 5: TRAIN LINEAR REGRESSION MODEL
# ==========================================

print("\nCREATING LINEAR REGRESSION MODEL")

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

print("\nLinear Regression pipeline created successfully!")

print("\nTRAINING LINEAR REGRESSION MODEL...")

linear_model.fit(X_train, y_train)

print("\nLINEAR REGRESSION MODEL TRAINED SUCCESSFULLY!")
# ==========================================
# STEP 6: EVALUATE LINEAR REGRESSION
# ==========================================

print("\nEVALUATING LINEAR REGRESSION MODEL")

y_pred_linear = linear_model.predict(X_test)

linear_r2 = r2_score(y_test, y_pred_linear)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_linear)
)

linear_mae = mean_absolute_error(
    y_test, y_pred_linear
)

print("\nLINEAR REGRESSION RESULTS")

print("R2 Score:", linear_r2)
print("RMSE:", linear_rmse, "km")
print("MAE:", linear_mae, "km")

print("\nACTUAL VS PREDICTED DIAMETERS")

results_df = pd.DataFrame({
    "Actual Diameter": y_test.head(10).values,
    "Predicted Diameter": y_pred_linear[:10]
})

print(results_df)

print("\nLINEAR REGRESSION EVALUATION COMPLETED!")

# ==========================================
# STEP 7: TRAIN RANDOM FOREST REGRESSOR
# ==========================================

print("\nCREATING RANDOM FOREST REGRESSION MODEL")

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

print("\nRandom Forest pipeline created successfully!")

print("\nTRAINING RANDOM FOREST REGRESSION MODEL...")

random_forest_model.fit(X_train, y_train)

print("\nRANDOM FOREST REGRESSION MODEL TRAINED SUCCESSFULLY!")

# ==========================================
# STEP 8: EVALUATE RANDOM FOREST REGRESSOR
# ==========================================

print("\nEVALUATING RANDOM FOREST REGRESSION MODEL")

y_pred_rf = random_forest_model.predict(X_test)

rf_r2 = r2_score(y_test, y_pred_rf)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

rf_mae = mean_absolute_error(
    y_test, y_pred_rf
)

print("\nRANDOM FOREST REGRESSION RESULTS")

print("R2 Score:", rf_r2)
print("RMSE:", rf_rmse, "km")
print("MAE:", rf_mae, "km")

print("\nACTUAL VS PREDICTED DIAMETERS")

rf_results_df = pd.DataFrame({
    "Actual Diameter": y_test.head(10).values,
    "Predicted Diameter": y_pred_rf[:10]
})

print(rf_results_df)

print("\nRANDOM FOREST EVALUATION COMPLETED!")


# ==========================================
# STEP 9: TRAIN GRADIENT BOOSTING REGRESSOR
# ==========================================

print("\nCREATING GRADIENT BOOSTING REGRESSION MODEL")

gradient_boosting_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ))
    ]
)

print("\nGradient Boosting pipeline created successfully!")

print("\nTRAINING GRADIENT BOOSTING REGRESSION MODEL...")

gradient_boosting_model.fit(X_train, y_train)

print("\nGRADIENT BOOSTING REGRESSION MODEL TRAINED SUCCESSFULLY!")

# ==========================================
# STEP 10: EVALUATE GRADIENT BOOSTING
# ==========================================

print("\nEVALUATING GRADIENT BOOSTING REGRESSION MODEL")

y_pred_gb = gradient_boosting_model.predict(X_test)

gb_r2 = r2_score(y_test, y_pred_gb)

gb_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_gb)
)

gb_mae = mean_absolute_error(
    y_test, y_pred_gb
)

print("\nGRADIENT BOOSTING REGRESSION RESULTS")
print("R2 Score:", gb_r2)
print("RMSE:", gb_rmse, "km")
print("MAE:", gb_mae, "km")

print("\nGRADIENT BOOSTING EVALUATION COMPLETED!")


# ==========================================
# STEP 11: COMPARE ALL REGRESSION MODELS
# ==========================================

print("\nCOMPARING ALL REGRESSION MODELS")

regression_comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "R2 Score": [
        linear_r2,
        rf_r2,
        gb_r2
    ],
    "RMSE": [
        linear_rmse,
        rf_rmse,
        gb_rmse
    ],
    "MAE": [
        linear_mae,
        rf_mae,
        gb_mae
    ]
})

print("\nREGRESSION MODEL COMPARISON")
print(regression_comparison.round(4).to_string(index=False))

# Save comparison results
os.makedirs("data/processed", exist_ok=True)

regression_comparison.to_csv(
    "data/processed/regression_model_comparison.csv",
    index=False
)

print("\nREGRESSION COMPARISON SAVED SUCCESSFULLY!")
print("File: data/processed/regression_model_comparison.csv")


# ==========================================
# STEP 12: SAVE BEST REGRESSION MODEL
# ==========================================

print("\nSAVING BEST DIAMETER REGRESSION MODEL")

os.makedirs("models", exist_ok=True)

joblib.dump(
    gradient_boosting_model,
    "models/best_diameter_regression_model.pkl"
)

print("\nBEST REGRESSION MODEL SAVED SUCCESSFULLY!")
print("Model: Gradient Boosting Regressor")
print("File: models/best_diameter_regression_model.pkl")
