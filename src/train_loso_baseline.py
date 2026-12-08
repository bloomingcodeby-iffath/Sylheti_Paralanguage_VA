
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import LeaveOneGroupOut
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

# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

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
    / "LOSO_6_speakers_1260"
)

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]

EXPECTED_SPEAKERS = [
    "arfat",
    "chaity",
    "fariba",
    "joy",
    "sadikul",
    "wasima"
]

METADATA_COLUMNS = [
    "filename",
    "emotion",
    "speaker_id",
    "gender",
    "sentence_id",
    "take"
]

EXPECTED_RECORDINGS = 1260
EXPECTED_SPEAKER_COUNT = 6
RECORDINGS_PER_SPEAKER = 210
RECORDINGS_PER_EMOTION = 180
RECORDINGS_PER_SPEAKER_EMOTION = 30
EXPECTED_FEATURE_COUNT = 34

# Expected fold sizes:
# 5 training speakers = 1050 recordings
# 1 testing speaker = 210 recordings

EXPECTED_TRAIN_SIZE = 1050
EXPECTED_TEST_SIZE = 210

# ==================================================
# 2. LOAD DATASET
# ==================================================

print("=" * 65)
print("SYLHETI EMOTION CLASSIFICATION - 6 SPEAKER LOSO")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Total recordings:", len(df))
print("Total columns:", len(df.columns))

# --------------------------------------------------
# Required metadata columns
# --------------------------------------------------

missing_columns = [
    col for col in METADATA_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

# --------------------------------------------------
# Dataset size validation
# --------------------------------------------------

if len(df) != EXPECTED_RECORDINGS:
    raise ValueError(
        f"Expected {EXPECTED_RECORDINGS} recordings, "
        f"found {len(df)}."
    )

if df["filename"].duplicated().any():
    raise ValueError("Duplicate filenames detected.")

# --------------------------------------------------
# Speaker and emotion validation
# --------------------------------------------------

if set(df["speaker_id"].unique()) != set(EXPECTED_SPEAKERS):
    raise ValueError("Unexpected speaker IDs detected.")

if set(df["emotion"].unique()) != set(EMOTIONS):
    raise ValueError("Unexpected emotion labels detected.")

speaker_counts = df["speaker_id"].value_counts()

if not (speaker_counts == RECORDINGS_PER_SPEAKER).all():
    raise ValueError("Incorrect recordings per speaker.")

emotion_counts = df["emotion"].value_counts()

if not (emotion_counts == RECORDINGS_PER_EMOTION).all():
    raise ValueError("Incorrect recordings per emotion.")

speaker_emotion_counts = (
    df.groupby(["speaker_id", "emotion"])
    .size()
)

if not (
    speaker_emotion_counts
    == RECORDINGS_PER_SPEAKER_EMOTION
).all():
    raise ValueError(
        "Incorrect speaker-emotion distribution."
    )

# --------------------------------------------------
# Gender consistency validation
# --------------------------------------------------

speaker_gender_counts = (
    df.groupby("speaker_id")["gender"]
    .nunique()
)

if not (speaker_gender_counts == 1).all():
    raise ValueError(
        "Inconsistent gender labels for a speaker."
    )

speaker_gender = (
    df.groupby("speaker_id")["gender"]
    .first()
)

if set(speaker_gender.unique()) != {"m", "f"}:
    raise ValueError(
        "Expected gender labels 'm' and 'f'."
    )

gender_distribution = speaker_gender.value_counts()

if gender_distribution.to_dict() != {"m": 3, "f": 3}:
    raise ValueError(
        "Expected 3 male and 3 female speakers."
    )

print("\nDataset validation passed.")

print("\nSpeaker distribution:")
print(speaker_counts.sort_index().to_string())

print("\nEmotion distribution:")
print(emotion_counts.sort_index().to_string())

print("\nGender distribution:")
print(gender_distribution.to_string())

# ==================================================
# 3. SELECT ONLY ACOUSTIC FEATURES
# ==================================================

# All metadata columns are excluded.
# sentence_id and take are NOT model inputs.

feature_columns = [
    col for col in df.columns
    if col not in METADATA_COLUMNS
    and pd.api.types.is_numeric_dtype(df[col])
]

if len(feature_columns) != EXPECTED_FEATURE_COUNT:
    raise ValueError(
        f"Expected {EXPECTED_FEATURE_COUNT} acoustic features, "
        f"found {len(feature_columns)}: {feature_columns}"
    )

X = df[feature_columns].copy()
y = df["emotion"].copy()
groups = df["speaker_id"].copy()

# Missing values

if X.isnull().any().any():
    raise ValueError("Missing feature values detected.")

# Infinite values

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Infinite feature values detected.")

# Constant features

constant_features = [
    col for col in feature_columns
    if X[col].nunique() <= 1
]

if constant_features:
    raise ValueError(
        f"Constant features detected: {constant_features}"
    )

print("\nFeature validation passed.")
print("Acoustic features:", len(feature_columns))
print("Metadata excluded:", METADATA_COLUMNS)

# ==================================================
# 4. DEFINE MODELS
# ==================================================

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

# ==================================================
# 5. PREPARE OUTPUT DIRECTORY
# ==================================================

OUTPUT_FILES = [
    "loso_fold_metrics.csv",
    "loso_per_class_report.csv",
    "loso_predictions.csv",
    "loso_model_summary.csv",
    "loso_gender_summary.csv",
    "confusion_matrix_svm.csv",
    "confusion_matrix_random_forest.csv",
    "confusion_matrix_dummy_uniform.csv",
    "confusion_matrix_dummy_most_frequent.csv"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

existing_files = [
    filename
    for filename in OUTPUT_FILES
    if (OUTPUT_DIR / filename).exists()
]

if existing_files:
    raise FileExistsError(
        "Previous LOSO result files already exist. "
        "They will not be overwritten.\n"
        f"Existing files: {existing_files}\n"
        "To run a new experiment, change OUTPUT_DIR "
        "to a new folder name."
    )

# ==================================================
# 6. LEAVE-ONE-SPEAKER-OUT
# ==================================================

logo = LeaveOneGroupOut()

fold_results = []
per_class_results = []
all_predictions = []

model_confusions = {
    name: np.zeros(
        (len(EMOTIONS), len(EMOTIONS)),
        dtype=int
    )
    for name in models
}

print("\nStarting 6-speaker LOSO evaluation...\n")

for fold_number, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_speakers = sorted(
        groups.iloc[train_idx].unique()
    )

    test_speakers = groups.iloc[test_idx].unique()

    if len(test_speakers) != 1:
        raise ValueError(
            "Each fold must contain exactly one test speaker."
        )

    test_speaker = test_speakers[0]

    # --------------------------------------------------
    # Verify speaker independence
    # --------------------------------------------------

    if test_speaker in train_speakers:
        raise ValueError("Speaker leakage detected!")

    if len(train_speakers) != 5:
        raise ValueError(
            "Expected exactly 5 training speakers."
        )

    # --------------------------------------------------
    # Verify fold sizes
    # --------------------------------------------------

    if len(train_idx) != EXPECTED_TRAIN_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SIZE} training recordings, "
            f"found {len(train_idx)}."
        )

    if len(test_idx) != EXPECTED_TEST_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SIZE} testing recordings, "
            f"found {len(test_idx)}."
        )

    # --------------------------------------------------
    # Verify test speaker gender
    # --------------------------------------------------

    test_gender_values = (
        df.iloc[test_idx]["gender"].unique()
    )

    if len(test_gender_values) != 1:
        raise ValueError(
            "Inconsistent gender for test speaker."
        )

    test_gender = test_gender_values[0]

    # --------------------------------------------------
    # Verify emotion distribution
    # --------------------------------------------------

    if set(y_train.unique()) != set(EMOTIONS):
        raise ValueError(
            "Training fold is missing an emotion."
        )

    if set(y_test.unique()) != set(EMOTIONS):
        raise ValueError(
            "Test fold is missing an emotion."
        )

    train_emotion_counts = y_train.value_counts()

    test_emotion_counts = y_test.value_counts()

    if not (
        train_emotion_counts == 150
    ).all():
        raise ValueError(
            "Incorrect training emotion distribution."
        )

    if not (
        test_emotion_counts == 30
    ).all():
        raise ValueError(
            "Incorrect testing emotion distribution."
        )

    print("\n" + "=" * 65)
    print(f"FOLD {fold_number}: TEST SPEAKER = {test_speaker}")
    print("=" * 65)

    print("Training speakers:", train_speakers)
    print("Training recordings:", len(train_idx))
    print("Testing recordings:", len(test_idx))
    print("Test speaker gender:", test_gender)

    # ==================================================
    # 7. TRAIN AND EVALUATE EACH MODEL
    # ==================================================

    for model_name, model in models.items():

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

        print(f"\n{model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Weighted-F1: {weighted_f1:.4f}")

        fold_results.append({
            "fold": fold_number,
            "test_speaker": test_speaker,
            "gender": test_gender,
            "model": model_name,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1
        })

        # --------------------------------------------------
        # Per-class performance
        # --------------------------------------------------

        report = classification_report(
            y_test,
            predictions,
            labels=EMOTIONS,
            output_dict=True,
            zero_division=0
        )

        for emotion in EMOTIONS:

            per_class_results.append({
                "fold": fold_number,
                "test_speaker": test_speaker,
                "gender": test_gender,
                "model": model_name,
                "emotion": emotion,
                "precision": report[emotion]["precision"],
                "recall": report[emotion]["recall"],
                "f1_score": report[emotion]["f1-score"],
                "support": report[emotion]["support"]
            })

        # --------------------------------------------------
        # Pooled confusion matrix
        # --------------------------------------------------

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=EMOTIONS
        )

        model_confusions[model_name] += cm

        # --------------------------------------------------
        # Save individual predictions
        # --------------------------------------------------

        for filename, actual, predicted in zip(
            df.iloc[test_idx]["filename"],
            y_test,
            predictions
        ):

            all_predictions.append({
                "fold": fold_number,
                "test_speaker": test_speaker,
                "gender": test_gender,
                "model": model_name,
                "filename": filename,
                "actual_emotion": actual,
                "predicted_emotion": predicted,
                "correct": actual == predicted
            })

# ==================================================
# 8. SAVE FOLD RESULTS
# ==================================================

results_df = pd.DataFrame(fold_results)

results_df.to_csv(
    OUTPUT_DIR / "loso_fold_metrics.csv",
    index=False
)

per_class_df = pd.DataFrame(per_class_results)

per_class_df.to_csv(
    OUTPUT_DIR / "loso_per_class_report.csv",
    index=False
)

predictions_df = pd.DataFrame(all_predictions)

predictions_df.to_csv(
    OUTPUT_DIR / "loso_predictions.csv",
    index=False
)

# ==================================================
# 9. MODEL SUMMARY: MEAN AND STANDARD DEVIATION
# ==================================================

summary = (
    results_df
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
)

summary.to_csv(
    OUTPUT_DIR / "loso_model_summary.csv",
    index=False
)

# ==================================================
# 10. GENDER-WISE EXPLORATORY ANALYSIS
# ==================================================

gender_summary = (
    results_df[
        results_df["model"].isin(["SVM", "Random Forest"])
    ]
    .groupby(["model", "gender"])
    .agg(
        speaker_count=("test_speaker", "nunique"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean")
    )
    .reset_index()
)

gender_summary.to_csv(
    OUTPUT_DIR / "loso_gender_summary.csv",
    index=False
)

# ==================================================
# 11. SAVE POOLED CONFUSION MATRICES
# ==================================================

for model_name, cm in model_confusions.items():

    cm_df = pd.DataFrame(
        cm,
        index=EMOTIONS,
        columns=EMOTIONS
    )

    safe_name = model_name.lower().replace(" ", "_")

    cm_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{safe_name}.csv"
    )

# ==================================================
# 12. FINAL REPORT
# ==================================================

print("\n")
print("=" * 65)
print("6-SPEAKER LOSO EXPERIMENT COMPLETED")
print("=" * 65)

print("\nFOLD RESULTS:")

print(
    results_df[
        [
            "fold",
            "test_speaker",
            "model",
            "accuracy",
            "macro_f1"
        ]
    ].to_string(index=False)
)

print("\nMODEL SUMMARY: MEAN ± STD")

for _, row in summary.iterrows():

    print(f"\n{row['model']}")

    print(
        f"Accuracy: "
        f"{row['accuracy_mean']:.4f} "
        f"± {row['accuracy_std']:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{row['macro_f1_mean']:.4f} "
        f"± {row['macro_f1_std']:.4f}"
    )

    print(
        f"Weighted-F1: "
        f"{row['weighted_f1_mean']:.4f} "
        f"± {row['weighted_f1_std']:.4f}"
    )

print("\nGENDER-WISE EXPLORATORY RESULTS:")
print(gender_summary.to_string(index=False))

print("\nTOTAL FOLDS:", results_df["fold"].nunique())
print("TOTAL MODEL EVALUATIONS:", len(results_df))
print("TOTAL PREDICTIONS:", len(predictions_df))

print("\nSaved results in:")
print(OUTPUT_DIR)

print("\nOVERALL: 6-SPEAKER LOSO BASELINE FINISHED")
