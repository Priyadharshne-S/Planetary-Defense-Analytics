
# ==========================================
# VERIFY SAVED DIAMETER REGRESSION MODEL
# ==========================================

import pandas as pd
import joblib
import os

print("\nLOADING SAVED REGRESSION MODEL")

model = joblib.load(
    "models/best_diameter_regression_model.pkl"
)

print("\nSAVED REGRESSION MODEL LOADED SUCCESSFULLY!")

# Load test data
X_test = pd.read_csv(
    "data/processed/X_test_regression.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

# Select 10 sample records
sample_data = X_test.head(10)
actual_values = y_test.head(10).values

# Generate predictions
predictions = model.predict(sample_data)

# Display results
results = pd.DataFrame({
    "Actual Diameter (km)": actual_values,
    "Predicted Diameter (km)": predictions
})

print("\nSAMPLE DIAMETER PREDICTIONS")
print(results.round(3))

print("\nPREDICTION COUNT:", len(predictions))

print("\nMODEL VERIFICATION COMPLETED SUCCESSFULLY!")
