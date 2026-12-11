
import joblib

print("LOADING ORIGINAL CLASSIFICATION MODEL")

model = joblib.load(
    "models/best_pha_classification_model.pkl"
)

print("\nMODEL STRUCTURE:")
print(model)

print("\nMODEL TYPE:")
print(type(model))

print("\nMODEL PARAMETERS:")

if hasattr(model, "get_params"):
    params = model.get_params()

    for key, value in params.items():
        print(f"{key}: {value}")

print("\nMODEL INSPECTION COMPLETED!")
