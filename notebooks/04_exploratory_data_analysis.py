# --------------------------------
# PLANETARY DEFENSE ANALYTICS
# EXPLORATORY DATA ANALYSIS
# --------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
file_path = "data/pha_dataset.csv"

df = pd.read_csv(file_path, low_memory=False)

print("NASA ASTEROID DATASET LOADED SUCCESSFULLY!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nDataset information:")
print(df.info())

# --------------------------------
# STEP 21.2: PHA CLASS DISTRIBUTION
# --------------------------------

print("\nPHA CLASS DISTRIBUTION")

pha_counts = df["pha"].value_counts()

print(pha_counts)

print("\nPHA Percentage Distribution")

pha_percentage = df["pha"].value_counts(normalize=True) * 100

print(pha_percentage.round(2))

# Create bar chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df.dropna(subset=["pha"]),
    x="pha"
)

plt.title("Potentially Hazardous Asteroid Distribution")
plt.xlabel("PHA Status")
plt.ylabel("Number of Asteroids")

plt.tight_layout()
plt.savefig("visualizations/pha_distribution.png", dpi=300)
plt.show()


# --------------------------------
# STEP 21.4: ASTEROID DIAMETER DISTRIBUTION
# --------------------------------

print("\nASTEROID DIAMETER DISTRIBUTION")

diameter_data = df["diameter"].dropna()

print("\nDiameter Statistics:")
print(diameter_data.describe())

# Create histogram
plt.figure(figsize=(10, 5))

sns.histplot(
    diameter_data,
    bins=50,
    kde=True
)

plt.title("Distribution of Asteroid Diameters")
plt.xlabel("Diameter (km)")
plt.ylabel("Number of Asteroids")

plt.tight_layout()
plt.savefig("visualizations/diameter_distribution.png", dpi=300)
plt.show()



# --------------------------------
# STEP 21.5: ABSOLUTE MAGNITUDE DISTRIBUTION
# --------------------------------

print("\nABSOLUTE MAGNITUDE DISTRIBUTION")

magnitude_data = df["H"].dropna()

print("\nAbsolute Magnitude Statistics:")
print(magnitude_data.describe())

# Create histogram
plt.figure(figsize=(10, 5))

sns.histplot(
    magnitude_data,
    bins=50,
    kde=True
)

plt.title("Distribution of Asteroid Absolute Magnitude")
plt.xlabel("Absolute Magnitude (H)")
plt.ylabel("Number of Asteroids")

plt.tight_layout()
plt.savefig("visualizations/magnitude_distribution.png", dpi=300)
plt.show()


# --------------------------------
# STEP 21.6: ALBEDO DISTRIBUTION
# --------------------------------

print("\nALBEDO DISTRIBUTION")

albedo_data = df["albedo"].dropna()

print("\nAlbedo Statistics:")
print(albedo_data.describe())

# Create histogram
plt.figure(figsize=(10, 5))

sns.histplot(
    albedo_data,
    bins=50,
    kde=True
)

plt.title("Distribution of Asteroid Albedo")
plt.xlabel("Albedo")
plt.ylabel("Number of Asteroids")

plt.tight_layout()
plt.savefig("visualizations/albedo_distribution.png", dpi=300)
plt.show()


# --------------------------------
# STEP 21.7: ASTEROID ORBITAL CLASS DISTRIBUTION
# --------------------------------

print("\nASTEROID ORBITAL CLASS DISTRIBUTION")

class_counts = df["class"].value_counts()

print("\nAsteroid Class Counts:")
print(class_counts)

# Create bar chart
plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    y="class",
    order=class_counts.index
)

plt.title("Distribution of Asteroids by Orbital Class")
plt.xlabel("Number of Asteroids")
plt.ylabel("Orbital Class")

plt.tight_layout()
plt.savefig("visualizations/orbital_class_distribution.png", dpi=300)
plt.show()


# --------------------------------
# STEP 21.8: CORRELATION ANALYSIS
# --------------------------------

print("\nCORRELATION ANALYSIS")

correlation_columns = [
    "H", "diameter", "albedo",
    "e", "a", "q", "i"
]

correlation_data = df[correlation_columns]

correlation_matrix = correlation_data.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(2))

# Create heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Asteroid Properties")

plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png", dpi=300)
plt.show()


# --------------------------------
# STEP 21.9: EDA SUMMARY
# --------------------------------

print("\n" + "=" * 50)
print("EXPLORATORY DATA ANALYSIS SUMMARY")
print("=" * 50)

print("\n1. Total Asteroids:", len(df))

print("\n2. PHA Distribution:")
print(df["pha"].value_counts())

print("\n3. Asteroids with Diameter Data:",
      df["diameter"].count())

print("\n4. Average Diameter:",
      round(df["diameter"].mean(), 2), "km")

print("\n5. Average Absolute Magnitude:",
      round(df["H"].mean(), 2))

print("\n6. Average Albedo:",
      round(df["albedo"].mean(), 3))

print("\n7. Most Common Orbital Class:",
      df["class"].mode()[0])

print("\n8. Highest Diameter:",
      df["diameter"].max(), "km")

print("\nEDA COMPLETED SUCCESSFULLY!")
