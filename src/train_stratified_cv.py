
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import StratifiedKFold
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
    / "Stratified_5Fold_CV_1260"
)

RANDOM_STATE = 42
N_SPLITS = 5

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
print("STRATIFIED 5-FOLD CROSS VALIDATION")
print("=" * 70)


# ============================================================
# 2. PREVENT OVERWRITING EXISTING RESULTS
# ============================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty: {OUTPUT_DIR}\n"
        "Existing results will not be overwritten."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded.")
print("Total recordings:", len(df))

required_columns = {
    "filename",
    "speaker_id",
    "emotion",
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

if df["filename"].duplicated().any():
    raise ValueError("Duplicate filenames detected.")


# ============================================================
# 4. SELECT ACOUSTIC FEATURES
# ============================================================

metadata_columns = [
    "filename",
    "speaker_id",
    "emotion",
    "gender",
    "sentence_id",
    "take"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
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

print("Acoustic features:", len(feature_columns))
print("Speakers:", df["speaker_id"].nunique())
print("Emotion classes:", y.nunique())


# ============================================================
# 5. STRATIFIED 5-FOLD SPLIT
# ============================================================

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_splits = list(skf.split(X, y))

print("\nNumber of folds:", len(fold_splits))


# ============================================================
# 6. DEFINE MODELS
# ============================================================

models = {

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1,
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
# 7. RESULT STORAGE
# ============================================================

fold_metrics = []
predictions = []
per_class_results = []
split_assignments = []


# ============================================================
# 8. TRAIN AND EVALUATE
# ============================================================

print("\n" + "=" * 70)
print("FOLD-WISE MODEL EVALUATION")
print("=" * 70)

for fold_number, (train_idx, test_idx) in enumerate(
    fold_splits,
    start=1
):

    print("\n" + "-" * 65)
    print(f"FOLD {fold_number}/{N_SPLITS}")
    print("-" * 65)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))

    print(
        "Training speakers:",
        train_df["speaker_id"].nunique()
    )

    print(
        "Testing speakers:",
        test_df["speaker_id"].nunique()
    )

    # Save split assignment

    for index in train_idx:
        split_assignments.append({
            "filename": df.iloc[index]["filename"],
            "fold": fold_number,
            "split": "train"
        })

    for index in test_idx:
        split_assignments.append({
            "filename": df.iloc[index]["filename"],
            "fold": fold_number,
            "split": "test"
        })

    # Evaluate each model

    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        macro_f1 = f1_score(
            y_test,
            y_pred,
            labels=EMOTIONS,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            y_pred,
            labels=EMOTIONS,
            average="weighted",
            zero_division=0
        )

        print(
            f"{name}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )

        fold_metrics.append({
            "fold": fold_number,
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "train_size": len(X_train),
            "test_size": len(X_test)
        })

        # Per-class report

        report = classification_report(
            y_test,
            y_pred,
            labels=EMOTIONS,
            output_dict=True,
            zero_division=0
        )

        for emotion in EMOTIONS:

            per_class_results.append({
                "fold": fold_number,
                "model": name,
                "emotion": emotion,
                "precision": report[emotion]["precision"],
                "recall": report[emotion]["recall"],
                "f1_score": report[emotion]["f1-score"],
                "support": report[emotion]["support"]
            })

        # Recording-level predictions

        for index, actual, predicted in zip(
            test_idx,
            y_test,
            y_pred
        ):

            predictions.append({
                "filename": df.iloc[index]["filename"],
                "speaker_id": df.iloc[index]["speaker_id"],
                "gender": df.iloc[index]["gender"],
                "sentence_id": df.iloc[index]["sentence_id"],
                "fold": fold_number,
                "model": name,
                "actual": actual,
                "predicted": predicted,
                "correct": actual == predicted
            })


# ============================================================
# 9. CREATE DATAFRAMES
# ============================================================

metrics_df = pd.DataFrame(fold_metrics)
predictions_df = pd.DataFrame(predictions)
per_class_df = pd.DataFrame(per_class_results)
split_df = pd.DataFrame(split_assignments)


# ============================================================
# 10. OVERALL SUMMARY
# ============================================================

summary_df = (
    metrics_df
    .groupby("model")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        weighted_f1_std=("weighted_f1", "std")
    )
    .reset_index()
    .fillna(0)
)

print("\n" + "=" * 70)
print("STRATIFIED 5-FOLD FINAL SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))


# ============================================================
# 11. POOLED CONFUSION MATRICES
# ============================================================

for model_name in models:

    model_data = predictions_df[
        predictions_df["model"] == model_name
    ]

    cm = confusion_matrix(
        model_data["actual"],
        model_data["predicted"],
        labels=EMOTIONS
    )

    cm_df = pd.DataFrame(
        cm,
        index=EMOTIONS,
        columns=EMOTIONS
    )

    safe_name = model_name.lower().replace(" ", "_")

    cm_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{safe_name}.csv"
    )


# ============================================================
# 12. SPLIT INFORMATION
# ============================================================

split_info = []

for fold_number, (train_idx, test_idx) in enumerate(
    fold_splits,
    start=1
):

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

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

    split_info.append({
        "fold": fold_number,
        "train_recordings": len(train_idx),
        "test_recordings": len(test_idx),
        "training_speakers": len(train_speakers),
        "testing_speakers": len(test_speakers),
        "common_speakers": len(common_speakers),
        "common_sentence_ids": len(common_sentences),
        "common_speaker_sentence_pairs": len(common_pairs)
    })

split_info_df = pd.DataFrame(split_info)


# ============================================================
# 13. SAVE RESULTS
# ============================================================

metrics_df.to_csv(
    OUTPUT_DIR / "fold_metrics.csv",
    index=False
)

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

split_df.to_csv(
    OUTPUT_DIR / "split_assignment.csv",
    index=False
)

split_info_df.to_csv(
    OUTPUT_DIR / "split_information.csv",
    index=False
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("RESULT VALIDATION")
print("=" * 70)

print("Folds:", metrics_df["fold"].nunique())
print("Models:", metrics_df["model"].nunique())
print("Fold evaluations:", len(metrics_df))
print("Prediction rows:", len(predictions_df))
print("Per-class rows:", len(per_class_df))

assert metrics_df["fold"].nunique() == 5
assert len(metrics_df) == 20
assert len(predictions_df) == 1260 * 4
assert len(per_class_df) == 5 * 4 * 7

assert predictions_df.groupby("model").size().eq(1260).all()

assert (
    predictions_df
    .groupby(["model", "filename"])
    .size()
    .eq(1)
    .all()
)

print("\nAll validation checks passed!")

print("\nSaved files:")

for file_path in sorted(OUTPUT_DIR.iterdir()):
    print("-", file_path.name)

print("\n" + "=" * 70)
print("STRATIFIED 5-FOLD EXPERIMENT COMPLETED")
print("=" * 70)

print("Output directory:", OUTPUT_DIR)
