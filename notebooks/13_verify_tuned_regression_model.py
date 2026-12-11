
import pandas as pd
import numpy as np
import joblib

print("LOADING TUNED REGRESSION MODEL")

model = joblib.load(
    "models/tuned_diameter_regression_model.pkl"
)

X_test = pd.read_csv(
    "data/processed/X_test_regression.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test_regression.csv"
).squeeze()

print("\nMODEL LOADED SUCCESSFULLY!")

print("\nGENERATING PREDICTIONS")

sample_X = X_test.head(10)
actual = y_test.head(10)

predicted = model.predict(sample_X)

results = pd.DataFrame({
    "Actual Diameter (km)": actual.values,
    "Predicted Diameter (km)": predicted,
})

results["Absolute Error (km)"] = abs(
    results["Actual Diameter (km)"]
    - results["Predicted Diameter (km)"]
)

print("\nSAMPLE PREDICTIONS:")
print(results.round(4))

print("\nVALIDATION CHECKS")

print(
    "All predictions finite:",
    np.isfinite(predicted).all()
)

print(
    "All predictions non-negative:",
    (predicted >= 0).all()
)

print("\nTUNED REGRESSION MODEL VERIFICATION COMPLETED!")
