
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# ==========================================
# STEP 1: LOAD TRAINING DATA
# ==========================================

print("LOADING TRAINING DATASETS")

X_classification = pd.read_csv(
    "data/processed/X_train_classification.csv"
)

X_regression = pd.read_csv(
    "data/processed/X_train_regression.csv"
)

print("Classification:", X_classification.shape)
print("Regression:", X_regression.shape)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# ==========================================
# STEP 2: DEFINE VIF FUNCTION
# ==========================================


def calculate_vif(data):

    # Handle infinite values and missing values
    clean_data = data.replace(
        [np.inf, -np.inf],
        np.nan
    ).copy()

    # Median imputation for VIF diagnostics only
    for column in clean_data.columns:
        median_value = clean_data[column].median()
        clean_data[column] = clean_data[column].fillna(
            median_value
        )

    if clean_data.isnull().any().any():
        raise ValueError(
            "Some columns contain only missing values."
        )

    results = []

    for feature in clean_data.columns:

        other_features = clean_data.drop(
            columns=[feature]
        )

        target = clean_data[feature]

        model = LinearRegression()
        model.fit(other_features, target)

        r_squared = model.score(
            other_features,
            target
        )

        if r_squared >= 0.999999:
            vif = np.inf
        else:
            vif = 1 / (1 - r_squared)

        results.append({
            "Feature": feature,
            "VIF": vif
        })

    return pd.DataFrame(results).sort_values(
        "VIF",
        ascending=False
    )


# ==========================================
# STEP 3: CLASSIFICATION CORRELATION
# ==========================================

print("\nCLASSIFICATION CORRELATION ANALYSIS")

classification_corr = X_classification.corr()

print(
    classification_corr.round(3).to_string()
)

classification_corr.to_csv(
    "data/processed/classification_correlation_matrix.csv"
)

# ==========================================
# STEP 4: CLASSIFICATION VIF
# ==========================================

print("\nCLASSIFICATION VIF ANALYSIS")

classification_vif = calculate_vif(
    X_classification
)

print(classification_vif.to_string(index=False))

classification_vif.to_csv(
    "data/processed/classification_vif.csv",
    index=False
)

# ==========================================
# STEP 5: REGRESSION CORRELATION
# ==========================================

print("\nREGRESSION CORRELATION ANALYSIS")

regression_corr = X_regression.corr()

print(
    regression_corr.round(3).to_string()
)

regression_corr.to_csv(
    "data/processed/regression_correlation_matrix.csv"
)

# ==========================================
# STEP 6: REGRESSION VIF
# ==========================================

print("\nREGRESSION VIF ANALYSIS")

regression_vif = calculate_vif(
    X_regression
)

print(regression_vif.to_string(index=False))

regression_vif.to_csv(
    "data/processed/regression_vif.csv",
    index=False
)

# ==========================================
# STEP 7: SAVE CORRELATION HEATMAPS
# ==========================================

plt.figure(figsize=(12, 9))

plt.imshow(
    classification_corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")
plt.xticks(
    range(len(classification_corr.columns)),
    classification_corr.columns,
    rotation=45
)
plt.yticks(
    range(len(classification_corr.columns)),
    classification_corr.columns
)

plt.title("Classification Feature Correlation")
plt.tight_layout()

plt.savefig(
    "visualizations/classification_correlation_heatmap.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(12, 9))

plt.imshow(
    regression_corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")
plt.xticks(
    range(len(regression_corr.columns)),
    regression_corr.columns,
    rotation=45
)
plt.yticks(
    range(len(regression_corr.columns)),
    regression_corr.columns
)

plt.title("Regression Feature Correlation")
plt.tight_layout()

plt.savefig(
    "visualizations/regression_correlation_heatmap.png",
    dpi=300
)

plt.show()

print("\nMULTICOLLINEARITY ANALYSIS COMPLETED!")
