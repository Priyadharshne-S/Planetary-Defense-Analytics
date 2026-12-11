import pandas as pd

# Load the original dataset
file_path = "data/pha_dataset.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

# --------------------------------
# STEP 2: PREPARE CLASSIFICATION DATA
# --------------------------------

# Keep only rows where PHA is available
classification_df = df.dropna(subset=["pha"]).copy()

print("\nCLASSIFICATION DATASET")
print("Shape:", classification_df.shape)

print("\nPHA distribution:")
print(classification_df["pha"].value_counts())

print("\nPHA percentage distribution:")
print(
    classification_df["pha"]
    .value_counts(normalize=True)
    .mul(100)
    .round(3)
)

# --------------------------------
# STEP 3: SELECT CLASSIFICATION FEATURES
# --------------------------------



columns_to_drop = [
    "id", "spkid", "full_name", "pdes", "name",
    "prefix", "pha", "neo", "moid", "moid_ld",
    "orbit_id", "class", "diameter", "diameter_sigma",
    "albedo", "epoch", "epoch_mjd", "epoch_cal",
    "equinox", "tp", "tp_cal", "ad", "n",
    "per", "per_y", "rms"
]



# Remove uncertainty columns
sigma_columns = [
    col for col in classification_df.columns
    if col.startswith("sigma_")
]

columns_to_drop.extend(sigma_columns)

# Create feature dataset
X_classification = classification_df.drop(
    columns=columns_to_drop
)

# Create target variable
y_classification = classification_df["pha"]

print("\nCLASSIFICATION FEATURES")
print("Feature dataset shape:", X_classification.shape)
print("Target dataset shape:", y_classification.shape)

print("\nSelected features:")
print(X_classification.columns.tolist())

# --------------------------------
# STEP 5: CHECK MISSING VALUES
# --------------------------------

print("\nMISSING VALUES IN CLASSIFICATION FEATURES")

missing_values = X_classification.isnull().sum()

print(missing_values[missing_values > 0])

print("\nTotal missing values:")
print(X_classification.isnull().sum().sum())

# --------------------------------
# STEP 8: ANGULAR FEATURE ENGINEERING
# --------------------------------

import numpy as np

# Convert angular features from degrees to radians
for col in ["om", "w", "ma"]:
    radians = np.deg2rad(X_classification[col])

    X_classification[col + "_sin"] = np.sin(radians)
    X_classification[col + "_cos"] = np.cos(radians)

# Remove original angular columns
X_classification = X_classification.drop(
    columns=["om", "w", "ma"]
)

print("\nFEATURES AFTER ANGULAR TRANSFORMATION")
print("New shape:", X_classification.shape)

print("\nUpdated feature names:")
print(X_classification.columns.tolist())

# --------------------------------
# STEP 10: FINAL CLASSIFICATION CHECK
# --------------------------------

print("\nFINAL CLASSIFICATION DATA CHECK")

print("Feature shape:", X_classification.shape)
print("Target shape:", y_classification.shape)

print("\nMissing values in features:")
print(X_classification.isnull().sum())

print("\nTarget distribution:")
print(y_classification.value_counts())

print("\nInfinite values:")
print(np.isinf(X_classification.select_dtypes(include="number")).sum().sum())

# --------------------------------
# STEP 11: TRAIN-TEST SPLIT
# --------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_classification,
    y_classification,
    test_size=0.20,
    random_state=42,
    stratify=y_classification
)

print("\nCLASSIFICATION TRAIN-TEST SPLIT")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# --------------------------------
# STEP 12: SAVE CLASSIFICATION DATA
# --------------------------------

import os

# Create processed data folder
os.makedirs("data/processed", exist_ok=True)

# Save training and testing datasets
X_train.to_csv("data/processed/X_train_classification.csv", index=False)
X_test.to_csv("data/processed/X_test_classification.csv", index=False)

y_train.to_csv("data/processed/y_train_classification.csv", index=False)
y_test.to_csv("data/processed/y_test_classification.csv", index=False)

print("\nCLASSIFICATION DATASETS SAVED SUCCESSFULLY!")


# --------------------------------
# STEP 13: PREPARE REGRESSION DATA
# --------------------------------

# Keep only asteroids with known diameter
regression_df = df.dropna(subset=["diameter"]).copy()

print("\nREGRESSION DATASET")
print("Shape:", regression_df.shape)

print("\nDiameter statistics:")
print(regression_df["diameter"].describe())

print("\nMissing diameter values:")
print(regression_df["diameter"].isnull().sum())


# --------------------------------
# STEP 14: SELECT REGRESSION FEATURES
# --------------------------------

regression_columns_to_drop = [
    "id", "spkid", "full_name", "pdes", "name",
    "prefix", "pha", "diameter", "diameter_sigma",
    "orbit_id", "class", "neo", "moid", "moid_ld",
    "epoch_cal", "epoch_mjd", "equinox",
    "tp_cal"
]

# Remove uncertainty columns
regression_sigma_columns = [
    col for col in regression_df.columns
    if col.startswith("sigma_")
]

regression_columns_to_drop = [
    "id", "spkid", "full_name", "pdes", "name",
    "prefix", "pha", "diameter", "diameter_sigma",
    "orbit_id", "class", "neo", "moid", "moid_ld",
    "epoch", "epoch_cal", "epoch_mjd", "equinox",
    "tp", "tp_cal", "ad", "n", "per", "per_y", "rms"
]

# Create features and target
X_regression = regression_df.drop(
    columns=regression_columns_to_drop
)

y_regression = regression_df["diameter"]

print("\nREGRESSION FEATURES")
print("Feature shape:", X_regression.shape)
print("Target shape:", y_regression.shape)

print("\nSelected features:")
print(X_regression.columns.tolist())


# --------------------------------
# REGRESSION FEATURE SELECTION
# --------------------------------

regression_columns_to_drop = [
    "id", "spkid", "full_name", "pdes", "name",
    "prefix", "pha", "diameter", "diameter_sigma",
    "orbit_id", "class", "neo", "moid", "moid_ld",
    "epoch", "epoch_cal", "epoch_mjd", "equinox",
    "tp", "tp_cal", "ad", "n", "per", "per_y", "rms"
]

# Identify all sigma columns
regression_sigma_columns = [
    col for col in regression_df.columns
    if col.startswith("sigma_")
]

# Add sigma columns to the removal list
regression_columns_to_drop.extend(regression_sigma_columns)

# Create features and target
X_regression = regression_df.drop(
    columns=regression_columns_to_drop
)

y_regression = regression_df["diameter"]

print("\nREFINED REGRESSION FEATURES")
print("Feature shape:", X_regression.shape)
print("Selected features:")
print(X_regression.columns.tolist())


# --------------------------------
# STEP 17: ANGULAR TRANSFORMATION
# --------------------------------

import numpy as np

for col in ["om", "w", "ma"]:
    radians = np.deg2rad(X_regression[col])

    X_regression[col + "_sin"] = np.sin(radians)
    X_regression[col + "_cos"] = np.cos(radians)

# Remove original angular columns
X_regression = X_regression.drop(
    columns=["om", "w", "ma"]
)

print("\nREGRESSION FEATURES AFTER ANGULAR TRANSFORMATION")
print("Feature shape:", X_regression.shape)
print("Feature names:")
print(X_regression.columns.tolist())

print("\nMissing values:")
print(X_regression.isnull().sum())

print("\nTotal missing values:")
print(X_regression.isnull().sum().sum())

# --------------------------------
# STEP 18: REGRESSION TRAIN-TEST SPLIT
# --------------------------------

from sklearn.model_selection import train_test_split

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_regression,
    y_regression,
    test_size=0.20,
    random_state=42
)

print("\nREGRESSION TRAIN-TEST SPLIT")

print("Training features:", X_train_reg.shape)
print("Testing features:", X_test_reg.shape)

print("Training target:", y_train_reg.shape)
print("Testing target:", y_test_reg.shape)

print("\nTraining target statistics:")
print(y_train_reg.describe())

print("\nTesting target statistics:")
print(y_test_reg.describe())

# --------------------------------
# STEP 19: SAVE REGRESSION DATASETS
# --------------------------------

import os

os.makedirs("data/processed", exist_ok=True)

X_train_reg.to_csv(
    "data/processed/X_train_regression.csv",
    index=False
)

X_test_reg.to_csv(
    "data/processed/X_test_regression.csv",
    index=False
)

y_train_reg.to_csv(
    "data/processed/y_train_regression.csv",
    index=False
)

y_test_reg.to_csv(
    "data/processed/y_test_regression.csv",
    index=False
)

print("\nREGRESSION DATASETS SAVED SUCCESSFULLY!")

# --------------------------------
# STEP 20: VERIFY SAVED DATASETS
# --------------------------------

import os

print("\nVERIFYING PROCESSED DATASETS")

for file in os.listdir("data/processed"):
    if file.endswith(".csv"):
        file_path = os.path.join("data/processed", file)
        check_df = pd.read_csv(file_path)

        print(f"{file} | Shape: {check_df.shape}")

print("\nALL PROCESSED FILES VERIFIED!")
