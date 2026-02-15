import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# ===============================
# Setup
# ===============================
os.makedirs("model", exist_ok=True)

# ===============================
# Load dataset
# ===============================
df = pd.read_csv("crop_yield_final.csv")

# ===============================
# Encode categorical columns
# ===============================
encoders = {}
categorical_cols = ["State", "District", "Crop", "Season"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

joblib.dump(encoders, "model/encoders.pkl")

# ===============================
# Features & Targets
# ===============================
X = df[
    [
        "Year",
        "State",
        "District",
        "Crop",
        "Season",
        "Rainfall(mm)",
        "Fertilizer",
        "Pesticide"
    ]
]

y_reg = df["Yield(ton/ha)"]
y_cls = df["Yield_Class"]

# Encode class labels
cls_encoder = LabelEncoder()
y_cls = cls_encoder.fit_transform(y_cls)
joblib.dump(cls_encoder, "model/yield_class_encoder.pkl")

# ===============================
# Train-test split
# ===============================
X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

_, _, y_cls_train, y_cls_test = train_test_split(
    X, y_cls, test_size=0.2, random_state=42
)

# ===============================
# Models
# ===============================
reg_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

cls_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

# ===============================
# Train
# ===============================
reg_model.fit(X_train, y_reg_train)
cls_model.fit(X_train, y_cls_train)

# ===============================
# Save models
# ===============================
joblib.dump(reg_model, "model/yield_model.pkl")
joblib.dump(cls_model, "model/yield_class_model.pkl")

# ===============================
# Feature importance
# ===============================
fi = pd.DataFrame({
    "Feature": X.columns,
    "Importance": reg_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fi.to_csv("model/feature_importance.csv", index=False)

print("✅ Models trained | Encoders saved | Feature importance generated")
