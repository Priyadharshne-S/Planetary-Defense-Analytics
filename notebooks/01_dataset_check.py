import pandas as pd

file_path = "data/pha_dataset.csv"

df_sample = pd.read_csv(file_path, nrows=5)

print("Dataset loaded successfully!")
print("First 5 rows:")
print(df_sample.head())

print("\nColumn names:")
print(df_sample.columns.tolist())
print("\nDataset Information:")
df_info = pd.read_csv(file_path, nrows=1000)
df_info.info()

print("\nMissing Values:")
print(df_info.isnull().sum())
print("\nChecking complete dataset...")

df_full = pd.read_csv(file_path)

print("\nComplete Dataset Shape:")
print(df_full.shape)

print("\nMissing Values in Complete Dataset:")
print(df_full.isnull().sum())

print("\nTarget Column Information:")
print(df_full["pha"].value_counts())

print("\nDiameter Statistics:")
print(df_full["diameter"].describe())
print("\nDuplicate Analysis:")

print("Complete duplicate rows:",
      df_full.duplicated().sum())

print("Duplicate asteroid IDs:",
      df_full["id"].duplicated().sum())

print("\nPHA categories including missing values:")
print(df_full["pha"].value_counts(dropna=False))
