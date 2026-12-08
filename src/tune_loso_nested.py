
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    LeaveOneGroupOut,
    GroupKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. DIRECTORIES AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "features"
    / "speech_only_all_acoustic_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "features"
    / "model_results"
    / "LOSO_Nested_Tuning_1260"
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
print("NESTED LOSO HYPERPARAMETER TUNING")
print("=" * 70)


# ============================================================
# 2. PREVENT OVERWRITING EXISTING RESULTS
# ============================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder is not empty: {OUTPUT_DIR}\n"
        "Use a new output folder to preserve existing results."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded.")
print("Total recordings:", len(df))

required_columns = {"speaker_id", "emotion"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing required columns: "
        f"{required_columns - set(df.columns)}"
    )

if len(df) != 1260:
    raise ValueError("Expected exactly 1260 recordings.")

if df["speaker_id"].nunique() != 6:
    raise ValueError("Expected exactly 6 speakers.")

if set(df["emotion"].unique()) != set(EMOTIONS):
    raise ValueError("Unexpected emotion labels.")

metadata_columns = {
    "filename",
    "file_name",
    "speaker",
    "speaker_id",
    "gender",
    "emotion",
    "sentence_id",
    "sentence",
    "take",
    "recording_id",
    "gender_id",
    "emotion_id"
}

feature_columns = [
    col for col in df.select_dtypes(include=np.number).columns
    if col.lower() not in metadata_columns
]

X = df[feature_columns].copy()
y = df["emotion"].copy()
groups = df["speaker_id"].copy()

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

if df.duplicated().any():
    raise ValueError("Duplicate dataset rows detected.")

print("Acoustic features:", len(feature_columns))
print("Speakers:", groups.nunique())
print("Emotions:", y.nunique())

print("\nSpeaker distribution:")
print(groups.value_counts().sort_index())

print("\nEmotion distribution:")
print(y.value_counts().sort_index())


# ============================================================
# 4. MODEL DEFINITIONS
# ============================================================

def create_svm_baseline():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ])


def create_rf_baseline():

    return RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=1
    )


# SVM tuning

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(class_weight="balanced"))
])

svm_parameters = [
    {
        "clf__kernel": ["rbf"],
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto", 0.01, 0.1]
    },
    {
        "clf__kernel": ["linear"],
        "clf__C": [0.1, 1, 10, 100]
    }
]


# Random Forest tuning

rf_model = RandomForestClassifier(
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=1
)

rf_parameters = {
    "n_estimators": [300],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.5]
}


# ============================================================
# 5. RESULT STORAGE
# ============================================================

fold_metrics = []
predictions = []
per_class_results = []
best_parameters = []

outer_cv = LeaveOneGroupOut()


# ============================================================
# 6. OUTER LOSO LOOP
# ============================================================

for fold_number, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y, groups),
    start=1
):

    print("\n" + "=" * 70)
    print(f"OUTER FOLD {fold_number}/6")
    print("=" * 70)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    test_speaker = groups_test.iloc[0]

    print("Held-out speaker:", test_speaker)
    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))
    print("Training speakers:", groups_train.nunique())

    if test_speaker in groups_train.unique():
        raise RuntimeError("Speaker leakage detected!")

    # Inner CV: five training speakers, five group folds
    inner_cv = GroupKFold(n_splits=5)

    # --------------------------------------------------------
    # 6A. BASELINE SVM
    # --------------------------------------------------------

    svm_baseline = create_svm_baseline()
    svm_baseline.fit(X_train, y_train)

    svm_base_pred = svm_baseline.predict(X_test)

    # --------------------------------------------------------
    # 6B. TUNED SVM
    # --------------------------------------------------------

    svm_search = GridSearchCV(
        estimator=svm_pipeline,
        param_grid=svm_parameters,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    svm_search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    svm_tuned_pred = svm_search.predict(X_test)

    print("\nSVM best parameters:")
    print(svm_search.best_params_)
    print("Inner CV Macro-F1:", round(svm_search.best_score_, 4))

    # --------------------------------------------------------
    # 6C. BASELINE RANDOM FOREST
    # --------------------------------------------------------

    rf_baseline = create_rf_baseline()
    rf_baseline.fit(X_train, y_train)

    rf_base_pred = rf_baseline.predict(X_test)

    # --------------------------------------------------------
    # 6D. TUNED RANDOM FOREST
    # --------------------------------------------------------

    rf_search = GridSearchCV(
        estimator=rf_model,
        param_grid=rf_parameters,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    rf_search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    rf_tuned_pred = rf_search.predict(X_test)

    print("\nRF best parameters:")
    print(rf_search.best_params_)
    print("Inner CV Macro-F1:", round(rf_search.best_score_, 4))

    # --------------------------------------------------------
    # 6E. EVALUATE ALL MODELS
    # --------------------------------------------------------

    model_predictions = {
        "SVM Baseline": svm_base_pred,
        "SVM Tuned": svm_tuned_pred,
        "Random Forest Baseline": rf_base_pred,
        "Random Forest Tuned": rf_tuned_pred
    }

    for model_name, y_pred in model_predictions.items():

        accuracy = accuracy_score(y_test, y_pred)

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

        fold_metrics.append({
            "fold": fold_number,
            "test_speaker": test_speaker,
            "model": model_name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1
        })

        print(
            f"{model_name}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )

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
                "test_speaker": test_speaker,
                "model": model_name,
                "emotion": emotion,
                "precision": report[emotion]["precision"],
                "recall": report[emotion]["recall"],
                "f1_score": report[emotion]["f1-score"],
                "support": report[emotion]["support"]
            })

        for actual, predicted in zip(y_test, y_pred):

            predictions.append({
                "fold": fold_number,
                "test_speaker": test_speaker,
                "model": model_name,
                "actual": actual,
                "predicted": predicted
            })

    # --------------------------------------------------------
    # 6F. SAVE BEST PARAMETERS
    # --------------------------------------------------------

    best_parameters.append({
        "fold": fold_number,
        "test_speaker": test_speaker,
        "svm_inner_macro_f1": svm_search.best_score_,
        "svm_best_parameters": json.dumps(svm_search.best_params_),
        "rf_inner_macro_f1": rf_search.best_score_,
        "rf_best_parameters": json.dumps(rf_search.best_params_)
    })


# ============================================================
# 7. CREATE DATAFRAMES
# ============================================================

metrics_df = pd.DataFrame(fold_metrics)
predictions_df = pd.DataFrame(predictions)
per_class_df = pd.DataFrame(per_class_results)
parameters_df = pd.DataFrame(best_parameters)


# ============================================================
# 8. OVERALL SUMMARY
# ============================================================

summary = (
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
print("NESTED LOSO FINAL SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))


# ============================================================
# 9. CONFUSION MATRICES
# ============================================================

for model_name in metrics_df["model"].unique():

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
# 10. SAVE ALL RESULTS
# ============================================================

metrics_df.to_csv(
    OUTPUT_DIR / "nested_loso_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "nested_loso_predictions.csv",
    index=False
)

per_class_df.to_csv(
    OUTPUT_DIR / "nested_loso_per_class_report.csv",
    index=False
)

parameters_df.to_csv(
    OUTPUT_DIR / "nested_loso_best_parameters.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "nested_loso_model_summary.csv",
    index=False
)


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

print("\nSaved result files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name)

print("\nValidation:")
print("Outer folds:", metrics_df["fold"].nunique())
print("Models:", metrics_df["model"].nunique())
print("Total fold evaluations:", len(metrics_df))
print("Total predictions:", len(predictions_df))

assert metrics_df["fold"].nunique() == 6
assert len(metrics_df) == 24
assert len(predictions_df) == 5040

print("\n" + "=" * 70)
print("NESTED LOSO EXPERIMENT COMPLETED")
print("=" * 70)

print("Output directory:", OUTPUT_DIR)
