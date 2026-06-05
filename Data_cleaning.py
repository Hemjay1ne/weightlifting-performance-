import pandas as pd
import numpy as np

FEATURE_COLS = ["Sex", "Equipment", "Age", "BodyweightKg", 
                "BestSquatKg", "BestBenchKg", "BestDeadliftKg", "TotalKg", "Wilks"]

TARGET_COL = "PerformanceTier"

df = pd.read_csv("openpowerlifting.csv")

required_lifts = ["BestSquatKg", "BestBenchKg", "BestDeadliftKg", "TotalKg"]
df = df.dropna(subset=required_lifts)

df = df[~df["Place"].isin(["DQ", "DD", "NS", "G"])]

df = df[(df["BodyweightKg"].between(30, 300, inclusive="both")) & 
        (df["BestSquatKg"] > 0) &
        (df["BestBenchKg"] > 0) &
        (df["BestDeadliftKg"] > 0) &
        (df["TotalKg"] > 0)]

age_median = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median).clip(13, 90)

df = df.dropna(subset=["Wilks"])
df = df[df["Wilks"] > 0]

df["Sex"] = df["Sex"].str.strip().str.upper()
df["Equipment"] = df["Equipment"].str.strip()

common_equipment = df["Equipment"].value_counts().nlargest(4).index
df["Equipment"] = df["Equipment"].where(df["Equipment"].isin(common_equipment), other="Other")

def assign_tier(group):
    q33 = group["Wilks"].quantile(0.33)
    q67 = group["Wilks"].quantile(0.67)
    return pd.cut(group["Wilks"], bins=[-np.inf, q33, q67, np.inf], labels=["Low", "Mid", "Elite"])

df[TARGET_COL] = df.groupby("Sex", group_keys=False).apply(assign_tier)

keep = FEATURE_COLS + [TARGET_COL]
df = df[keep].copy()

df.to_csv("openpowerlifting_clean.csv", index=False)
