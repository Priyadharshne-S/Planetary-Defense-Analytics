
import pandas as pd
import numpy as np

# Load the original NASA asteroid dataset
file_path = "data/pha_dataset.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Original dataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())


print("\nMissing Values Analysis:")

missing_values = df.isnull().sum()

missing_summary = pd.DataFrame({
    "Missing Count": missing_values,
    "Missing Percentage": (missing_values / len(df)) * 100
})

missing_summary = missing_summary[
    missing_summary["Missing Count"] > 0
].sort_values(by="Missing Percentage", ascending=False)

print(missing_summary)


print("\nColumn Data Types:")

print(df.dtypes)

print("\nData Type Summary:")

print(df.dtypes.value_counts())

print("\nCategorical Column Analysis:")

categorical_columns = df.select_dtypes(
    include=["object", "str"]
).columns

for column in categorical_columns:
    print(f"\n{column}:")
    print("Unique values:", df[column].nunique())
    print(df[column].value_counts().head(10))


print("\nNumerical Column Analysis:")

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

print("\nNumerical Summary:")
print(df[numerical_columns].describe().T)

print("\nChecking Invalid Values:")

print("Negative eccentricity values:", (df["e"] < 0).sum())
print("Non-positive semi-major axis values:", (df["a"] <= 0).sum())
print("Negative diameter values:", (df["diameter"] < 0).sum())
print("Negative albedo values:", (df["albedo"] < 0).sum())


print("\nRecords with Invalid Semi-Major Axis:")

invalid_a = df[df["a"] <= 0]

print(invalid_a[["id", "full_name", "e", "a", "q", "pha", "diameter"]])

print("\nInvalid Semi-Major Axis Details:")
print(invalid_a[["a", "e", "q"]].describe())


print("\nDuplicate Records Analysis:")

print("Complete duplicate rows:", df.duplicated().sum())

print("Duplicate asteroid IDs:", df["id"].duplicated().sum())

print("Duplicate SPKIDs:", df["spkid"].duplicated().sum())
