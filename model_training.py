import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

CATEGORICAL_COLS = ["Sex", "Equipment"]
NUMERIC_COLS = ["Age", "BodyweightKg", "BestSquatKg", "BestBenchKg",
                "BestDeadliftKg", "TotalKg", "Wilks"]
TARGET_COL = "PerformanceTier"

df = pd.read_csv("openpowerlifting_clean.csv")

X = df[NUMERIC_COLS + CATEGORICAL_COLS]
y_raw = df[TARGET_COL].astype(str)

le = LabelEncoder()
y = le.fit_transform(y_raw)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, NUMERIC_COLS),
    ("cat", categorical_pipe, CATEGORICAL_COLS),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )),
])

model.fit(X_train, y_train)

joblib.dump(model, "powerlifting_model.pkl")
joblib.dump(le, "label_encoder.pkl")
