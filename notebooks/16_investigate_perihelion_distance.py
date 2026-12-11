
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: LOAD ORIGINAL DATA
# ==========================================

print("LOADING ORIGINAL DATASET")

df = pd.read_csv(
    "data/pha_dataset.csv",
    low_memory=False
)

# Keep records with known PHA labels and perihelion distance
df = df[["pha", "q"]].dropna()

df["q"] = pd.to_numeric(df["q"], errors="coerce")
df = df.dropna(subset=["q"])

print("Records available:", len(df))

# ==========================================
# STEP 2: PHA DISTRIBUTION
# ==========================================

print("\nPHA LABEL DISTRIBUTION")

print(df["pha"].value_counts())

# ==========================================
# STEP 3: PERIHELION DISTANCE SUMMARY
# ==========================================

print("\nPERIHELION DISTANCE BY PHA LABEL")

summary = df.groupby("pha")["q"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(summary)

# ==========================================
# STEP 4: COMPARE q < 1.3 AU
# ==========================================

df["q_below_1_3"] = df["q"] < 1.3

print("\nPHA DISTRIBUTION BY q < 1.3 AU")

comparison = pd.crosstab(
    df["q_below_1_3"],
    df["pha"],
    normalize="index"
) * 100

print(comparison.round(2))

# ==========================================
# STEP 5: VISUALIZATION
# ==========================================

plt.figure(figsize=(9, 6))

df.boxplot(
    column="q",
    by="pha",
    showfliers=False
)

plt.title("Perihelion Distance by PHA Classification")
plt.suptitle("")
plt.xlabel("PHA Label")
plt.ylabel("Perihelion Distance (AU)")
plt.tight_layout()

plt.savefig(
    "visualizations/perihelion_distance_by_pha.png",
    dpi=300
)

plt.show()

print("\nPERIHELION DISTANCE INVESTIGATION COMPLETED!")
