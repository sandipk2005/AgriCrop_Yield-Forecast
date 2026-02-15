import pandas as pd

# =====================================
# Load dataset
# =====================================
df = pd.read_csv("data/maharashtra_Crop yield.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("📌 Columns found:")
print(df.columns.tolist())

# =====================================
# Rename columns to standard ML names
# =====================================
df = df.rename(columns={
    "Crop_Year": "Year",
    "Annual_Rainfall": "Rainfall(mm)",
    "Yield": "Yield(ton/ha)"
})

# =====================================
# Drop missing or invalid values
# =====================================
df = df.dropna(subset=["Yield(ton/ha)"])
df = df[df["Yield(ton/ha)"] > 0]

# =====================================
# Create Yield Class (Decision Layer)
# =====================================
def classify_yield(y):
    if y < 1.5:
        return "Low"
    elif y <= 3.0:
        return "Medium"
    else:
        return "High"

df["Yield_Class"] = df["Yield(ton/ha)"].apply(classify_yield)

# =====================================
# Final dataset for ML
# =====================================
final_df = df[
    [
        "Year",
        "State",
        "District",
        "Crop",
        "Season",
        "Rainfall(mm)",
        "Fertilizer",
        "Pesticide",
        "Yield(ton/ha)",
        "Yield_Class"
    ]
]

# =====================================
# Save final dataset
# =====================================
final_df.to_csv("crop_yield_final.csv", index=False)

print("✅ crop_yield_final.csv created successfully")
print(final_df.head())
