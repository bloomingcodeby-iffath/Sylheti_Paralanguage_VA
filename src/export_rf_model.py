
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "features"
    / "speech_only_all_acoustic_features.csv"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "sylheti_rf_80_20.joblib"


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

SAMPLE_RATE = 16000

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]

METADATA_COLUMNS = [
    "filename",
    "emotion",
    "speaker_id",
    "gender",
    "sentence_id",
    "take"
]


# ============================================================
# 3. CHECK FILES
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if MODEL_PATH.exists():
    raise FileExistsError(
        f"Model already exists: {MODEL_PATH}\n"
        "Existing model will not be overwritten."
    )

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. LOAD AND VALIDATE DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

if len(df) != 1260:
    raise ValueError(f"Expected 1260 recordings, found {len(df)}")

if df["speaker_id"].nunique() != 6:
    raise ValueError("Expected exactly 6 speakers.")

if set(df["emotion"].unique()) != set(EMOTIONS):
    raise ValueError("Unexpected emotion labels.")

feature_columns = [
    col for col in df.columns
    if col not in METADATA_COLUMNS
    and pd.api.types.is_numeric_dtype(df[col])
]

if len(feature_columns) != 34:
    raise ValueError(
        f"Expected 34 features, found {len(feature_columns)}"
    )

X = df[feature_columns].copy()
y = df["emotion"].copy()

if X.isnull().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite feature values detected.")

if X.nunique().min() <= 1:
    raise ValueError("Constant feature detected.")

print("Dataset validation: PASS")
print("Recordings:", len(df))
print("Speakers:", df["speaker_id"].nunique())
print("Features:", len(feature_columns))


# ============================================================
# 5. REPRODUCE ORIGINAL 80:20 SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining recordings:", len(X_train))
print("Testing recordings:", len(X_test))


# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)


# ============================================================
# 7. VERIFY MODEL PERFORMANCE
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=EMOTIONS,
    average="macro",
    zero_division=0
)

print("\n===== MODEL VERIFICATION =====")

print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro-F1: {macro_f1:.4f}")

print("\nPreviously reported:")
print("Accuracy: 0.6508")
print("Macro-F1: 0.6460")


# ============================================================
# 8. SAVE MODEL AND METADATA
# ============================================================

model_bundle = {
    "model": model,
    "feature_columns": feature_columns,
    "emotions": EMOTIONS,
    "sample_rate": SAMPLE_RATE,
    "n_mfcc": 13,
    "n_fft": 1024,
    "hop_length": 256,
    "pitch_min": 65,
    "pitch_max": 400,
    "evaluation": {
        "method": "Stratified 80:20",
        "evaluation_type": "Speaker-dependent",
        "random_state": RANDOM_STATE,
        "training_recordings": len(X_train),
        "testing_recordings": len(X_test),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }
}

joblib.dump(model_bundle, MODEL_PATH)


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

loaded_bundle = joblib.load(MODEL_PATH)

assert len(loaded_bundle["feature_columns"]) == 34
assert len(loaded_bundle["emotions"]) == 7
assert len(loaded_bundle["model"].classes_) == 7

print("\nModel export validation: PASS")
print("Saved model:", MODEL_PATH)
print("File size:", MODEL_PATH.stat().st_size, "bytes")

print("\nMODEL EXPORT COMPLETED!")
