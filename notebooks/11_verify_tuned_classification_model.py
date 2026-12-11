
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

print("LOADING SAVED TUNED CLASSIFICATION MODEL")

# Load the saved model
model = joblib.load("models/tuned_pha_classification_model.pkl")

# Load test datasets
X_test = pd.read_csv("data/processed/X_test_classification.csv")
y_test = pd.read_csv("data/processed/y_test_classification.csv").squeeze()

print("\nModel loaded successfully!")
print("Test data shape:", X_test.shape)

# Generate predictions
y_pred = model.predict(X_test)

# Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nFIRST 10 PREDICTIONS")
print(comparison.head(10))

# Evaluation
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))


print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    labels=["N", "Y"],
    target_names=["Non-PHA", "PHA"],
    zero_division=0
))

print("\nMODEL VERIFICATION COMPLETED SUCCESSFULLY!")
