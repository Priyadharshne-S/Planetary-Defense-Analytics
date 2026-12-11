import pandas as pd
import joblib

# Load the saved classification model
loaded_model = joblib.load(
    "models/best_pha_classification_model.pkl"
)

print("SAVED MODEL LOADED SUCCESSFULLY!")

# Load a small sample from the test dataset
X_test = pd.read_csv(
    "data/processed/X_test_classification.csv"
)

sample_data = X_test.head(10)

# Generate predictions
predictions = loaded_model.predict(sample_data)

print("\nSAMPLE PREDICTIONS:")
print(predictions)

print("\nPREDICTION COUNT:", len(predictions))

print("\nMODEL VERIFICATION COMPLETED SUCCESSFULLY!")
