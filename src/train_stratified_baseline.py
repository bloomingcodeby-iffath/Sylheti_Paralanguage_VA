
import json
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. DIRECTORIES AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "features"
    / "speech_only_all_acoustic_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "dataset"
    / "features"
    / "model_results"
    / "Stratified_80_20_1260"
)

RANDOM_STATE = 42

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]

print("=" * 70)
print("STRATIFIED 80:20 EXPERIMENT")
print("=" * 70)


# ============================================================
# 2. PREVENT OVERWRITING EXISTING RESULTS
# ============================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder is not empty: {OUTPUT_DIR}\n"
        "Existing results will not be overwritten."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded.")
print("Total recordings:", len(df))

required_columns = {
    "filename",
    "emotion",
    "speaker_id",
    "gender",
    "sentence_id",
    "take"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing columns: {required_columns - set(df.columns)}"
    )

if len(df) != 1260:
    raise ValueError("Expected exactly 1260 recordings.")

if df["speaker_id"].nunique() != 6:
    raise ValueError("Expected exactly 6 speakers.")

if set(df["emotion"].unique()) != set(EMOTIONS):
    raise ValueError("Unexpected emotion labels.")


# ============================================================
# 4. SELECT ACOUSTIC FEATURES
# ============================================================

metadata = [
    "filename",
    "emotion",
    "speaker_id",
    "gender",
    "sentence_id",
    "take"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata
    and pd.api.types.is_numeric_dtype(df[col])
]

X = df[feature_columns].copy()
y = df["emotion"].copy()

if len(feature_columns) != 34:
    raise ValueError(
        f"Expected 34 acoustic features, found {len(feature_columns)}."
    )

if X.isnull().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite feature values detected.")

if X.nunique().min() <= 1:
    raise ValueError("Constant feature detected.")

if df["filename"].duplicated().any():
    raise ValueError("Duplicate filenames detected.")

print("Acoustic features:", len(feature_columns))
print("Speakers:", df["speaker_id"].nunique())
print("Emotion classes:", y.nunique())


# ============================================================
# 5. STRATIFIED 80:20 SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

train_df = df.loc[X_train.index].copy()
test_df = df.loc[X_test.index].copy()

print("\nTraining recordings:", len(X_train))
print("Testing recordings:", len(X_test))

print("\nTraining emotion distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting emotion distribution:")
print(y_test.value_counts().sort_index())


# ============================================================
# 6. DEFINE MODELS
# ============================================================

models = {

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "Dummy Uniform": DummyClassifier(
        strategy="uniform",
        random_state=42
    ),

    "Dummy Most Frequent": DummyClassifier(
        strategy="most_frequent"
    )
}


# ============================================================
# 7. TRAIN AND EVALUATE
# ============================================================

summary_results = []
prediction_results = []
per_class_results = []

print("\n" + "=" * 70)
print("STRATIFIED 80:20 RESULTS")
print("=" * 70)

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=EMOTIONS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        labels=EMOTIONS,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    summary_results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

    # --------------------------------------------------------
    # Per-class classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        predictions,
        labels=EMOTIONS,
        output_dict=True,
        zero_division=0
    )

    for emotion in EMOTIONS:

        per_class_results.append({
            "model": name,
            "emotion": emotion,
            "precision": report[emotion]["precision"],
            "recall": report[emotion]["recall"],
            "f1_score": report[emotion]["f1-score"],
            "support": report[emotion]["support"]
        })

    # --------------------------------------------------------
    # Recording-level predictions
    # --------------------------------------------------------

    for index, actual, predicted in zip(
        X_test.index,
        y_test,
        predictions
    ):

        prediction_results.append({
            "filename": df.loc[index, "filename"],
            "speaker_id": df.loc[index, "speaker_id"],
            "gender": df.loc[index, "gender"],
            "sentence_id": df.loc[index, "sentence_id"],
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "model": name
        })

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=EMOTIONS
    )

    cm_df = pd.DataFrame(
        cm,
        index=EMOTIONS,
        columns=EMOTIONS
    )

    safe_name = name.lower().replace(" ", "_")

    cm_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{safe_name}.csv"
    )


# ============================================================
# 8. CREATE RESULT DATAFRAMES
# ============================================================

summary_df = pd.DataFrame(summary_results)

predictions_df = pd.DataFrame(prediction_results)

per_class_df = pd.DataFrame(per_class_results)


# ============================================================
# 9. DATA SPLIT OVERLAP ANALYSIS
# ============================================================

train_speakers = set(train_df["speaker_id"])
test_speakers = set(test_df["speaker_id"])

common_speakers = train_speakers & test_speakers

train_sentences = set(train_df["sentence_id"])
test_sentences = set(test_df["sentence_id"])

common_sentences = train_sentences & test_sentences

train_pairs = set(
    zip(train_df["speaker_id"], train_df["sentence_id"])
)

test_pairs = set(
    zip(test_df["speaker_id"], test_df["sentence_id"])
)

common_pairs = train_pairs & test_pairs

split_information = pd.DataFrame([{
    "total_recordings": len(df),
    "training_recordings": len(X_train),
    "testing_recordings": len(X_test),
    "train_test_ratio": "80:20",
    "random_state": RANDOM_STATE,
    "training_speakers": len(train_speakers),
    "testing_speakers": len(test_speakers),
    "common_speakers": len(common_speakers),
    "common_speaker_ids": json.dumps(sorted(common_speakers)),
    "common_sentence_ids": len(common_sentences),
    "common_speaker_sentence_pairs": len(common_pairs),
    "evaluation_type": "Speaker-dependent"
}])


# ============================================================
# 10. SAVE ALL RESULTS
# ============================================================

summary_df.to_csv(
    OUTPUT_DIR / "model_summary.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)

per_class_df.to_csv(
    OUTPUT_DIR / "per_class_report.csv",
    index=False
)

split_information.to_csv(
    OUTPUT_DIR / "split_information.csv",
    index=False
)


# Save exact train-test assignment for reproducibility

split_assignment = df[
    ["filename", "speaker_id", "emotion", "sentence_id"]
].copy()

split_assignment["split"] = "train"

split_assignment.loc[test_df.index, "split"] = "test"

split_assignment.to_csv(
    OUTPUT_DIR / "split_assignment.csv",
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\n" + "=" * 70)
print("DATA SPLIT OVERLAP ANALYSIS")
print("=" * 70)

print("Training speakers:", len(train_speakers))
print("Testing speakers:", len(test_speakers))
print("Common speakers:", len(common_speakers))
print("Common speaker IDs:", sorted(common_speakers))
print("Common sentence IDs:", len(common_sentences))
print("Common speaker-sentence combinations:", len(common_pairs))


# ============================================================
# 12. RESULT VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("RESULT VALIDATION")
print("=" * 70)

print("Outer split: 80:20")
print("Training recordings:", len(X_train))
print("Testing recordings:", len(X_test))
print("Models evaluated:", len(models))
print("Total prediction rows:", len(predictions_df))

assert len(X_train) == 1008
assert len(X_test) == 252
assert len(summary_df) == 4
assert len(predictions_df) == 1008
assert len(per_class_df) == 28

assert predictions_df.groupby("model").size().eq(252).all()

print("\nAll validation checks passed!")

print("\nSaved files:")

for file_path in sorted(OUTPUT_DIR.iterdir()):
    print("-", file_path.name)

print("\n" + "=" * 70)
print("STRATIFIED 80:20 EXPERIMENT COMPLETED")
print("=" * 70)

print("Output directory:", OUTPUT_DIR)
