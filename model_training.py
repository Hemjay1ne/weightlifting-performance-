import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# ── Column definitions (must match Data_cleaning.py) ──────────────────────────
CATEGORICAL_COLS = ["Sex", "Equipment"]
NUMERIC_COLS     = ["Age", "BodyweightKg", "BestSquatKg", "BestBenchKg",
                    "BestDeadliftKg", "TotalKg", "Wilks"]
TARGET_COL       = "PerformanceTier"

MODEL_PATH   = "powerlifting_model.pkl"
ENCODER_PATH = "label_encoder.pkl"


def load_data(path: str = "openpowerlifting_clean.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cleaned data file '{path}' not found.\n"
            "Run Data_cleaning.py first to generate it."
        )
    df = pd.read_csv(path)
    print(f"Loaded '{path}'  shape: {df.shape}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median-impute. Categorical: most-frequent-impute then ordinal-encode."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe,  NUMERIC_COLS),
        ("cat", categorical_pipe, CATEGORICAL_COLS),
    ])


def train(df: pd.DataFrame):
    # ── Validate columns ──────────────────────────────────────────────────────
    all_cols = NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COL]
    missing_cols = [c for c in all_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y_raw = df[TARGET_COL].astype(str)

    # ── Encode target ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"\nTarget classes: {list(le.classes_)}")
    print(f"Class distribution:\n{pd.Series(y_raw).value_counts().to_string()}")

    # ── Train / test split (stratified) ──────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── Build full pipeline ───────────────────────────────────────────────────
    preprocessor = build_preprocessor()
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

    # ── Cross-validation ──────────────────────────────────────────────────────
    print("\nRunning 5-fold cross-validation ...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"  CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Final fit on full training set ────────────────────────────────────────
    print("\nFitting final model ...")
    model.fit(X_train, y_train)

    # ── Evaluation on held-out test set ──────────────────────────────────────
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # ── Feature importances ───────────────────────────────────────────────────
    rf = model.named_steps["classifier"]
    feature_names = NUMERIC_COLS + CATEGORICAL_COLS
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    print("Top feature importances:")
    print(importances.sort_values(ascending=False).to_string())

    return model, le


def save_artifacts(model, le) -> None:
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)
    print(f"\nModel saved      -> '{MODEL_PATH}'")
    print(f"Label encoder    -> '{ENCODER_PATH}'")


def main():
    df = load_data()
    model, le = train(df)
    save_artifacts(model, le)
    print("\nDone.")


if __name__ == "__main__":
    main()