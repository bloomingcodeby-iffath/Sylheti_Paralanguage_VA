
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "features"
    / "model_results"
    / "LOSO_6_speakers_1260"
)

OUTPUT_DIR = RESULT_DIR / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SYLHETI EMOTION RECOGNITION - 6 SPEAKER LOSO VISUALIZATION")
print("=" * 65)


# ============================================================
# 2. LOAD EXISTING RESULTS
# ============================================================

required_files = [
    "loso_model_summary.csv",
    "loso_fold_metrics.csv",
    "loso_per_class_report.csv",
    "loso_gender_summary.csv",
    "confusion_matrix_svm.csv",
    "confusion_matrix_random_forest.csv",
    "confusion_matrix_dummy_uniform.csv",
    "confusion_matrix_dummy_most_frequent.csv",
]

for filename in required_files:
    if not (RESULT_DIR / filename).exists():
        raise FileNotFoundError(
            f"Required file not found: {filename}"
        )

overall = pd.read_csv(RESULT_DIR / "loso_model_summary.csv")
folds = pd.read_csv(RESULT_DIR / "loso_fold_metrics.csv")
per_class = pd.read_csv(RESULT_DIR / "loso_per_class_report.csv")
gender = pd.read_csv(RESULT_DIR / "loso_gender_summary.csv")

print("\nAll result files loaded successfully.")


# ============================================================
# 3. HELPER FUNCTION
# ============================================================

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {filename}")


# ============================================================
# 4. OVERALL MODEL COMPARISON
# ============================================================

print("\nOverall model results:")
print(overall.to_string(index=False))

# Detect metric columns from the existing summary.
accuracy_col = next(
    c for c in overall.columns
    if "accuracy" in c.lower() and "std" not in c.lower()
)

macro_f1_col = next(
    c for c in overall.columns
    if "macro" in c.lower() and "f1" in c.lower()
    and "std" not in c.lower()
)

model_col = next(
    c for c in overall.columns
    if "model" in c.lower()
)

plt.figure(figsize=(10, 6))
plt.bar(overall[model_col], overall[accuracy_col])
plt.ylabel("Accuracy")
plt.title("Overall Accuracy Comparison - 6-Speaker LOSO")
plt.xticks(rotation=15, ha="right")
save_plot("01_overall_accuracy.png")


plt.figure(figsize=(10, 6))
plt.bar(overall[model_col], overall[macro_f1_col])
plt.ylabel("Macro-F1")
plt.title("Overall Macro-F1 Comparison - 6-Speaker LOSO")
plt.xticks(rotation=15, ha="right")
save_plot("02_overall_macro_f1.png")


# ============================================================
# 5. SPEAKER-WISE PERFORMANCE
# ============================================================

speaker_col = next(
    c for c in folds.columns
    if "speaker" in c.lower()
)

svm_folds = folds[
    folds["model"].str.lower() == "svm"
].copy()

rf_folds = folds[
    folds["model"].str.lower().isin(
        ["random forest", "random_forest", "rf"]
    )
].copy()

plt.figure(figsize=(11, 6))

x = np.arange(len(svm_folds))
width = 0.35

plt.bar(
    x - width / 2,
    svm_folds["macro_f1"],
    width,
    label="SVM"
)

plt.bar(
    x + width / 2,
    rf_folds["macro_f1"],
    width,
    label="Random Forest"
)

plt.xticks(x, svm_folds[speaker_col], rotation=15)
plt.ylabel("Macro-F1")
plt.xlabel("Held-out Test Speaker")
plt.title("Speaker-wise Macro-F1 - LOSO")
plt.legend()
save_plot("03_speaker_wise_macro_f1.png")


# ============================================================
# 6. ACCURACY VS MACRO-F1
# ============================================================

x = np.arange(len(overall))
width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    x - width / 2,
    overall[accuracy_col],
    width,
    label="Accuracy"
)

plt.bar(
    x + width / 2,
    overall[macro_f1_col],
    width,
    label="Macro-F1"
)

plt.xticks(x, overall[model_col], rotation=15, ha="right")
plt.ylabel("Score")
plt.title("Accuracy vs Macro-F1 - LOSO")
plt.legend()
save_plot("04_accuracy_vs_macro_f1.png")


# ============================================================
# 7. CONFUSION MATRIX VISUALIZATION
# ============================================================

def plot_confusion_matrix(filename, title, output_name, normalize=False):

    cm = pd.read_csv(RESULT_DIR / filename, index_col=0)
    matrix = cm.to_numpy(dtype=float)

    labels = cm.index.tolist()

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums != 0
        )

    plt.figure(figsize=(9, 8))

    plt.imshow(
        matrix,
        interpolation="nearest",
        aspect="auto",
        vmin=0,
        vmax=1 if normalize else None
    )

    plt.colorbar(
        label="Proportion" if normalize else "Recordings"
    )

    plt.xticks(
        np.arange(len(labels)),
        labels,
        rotation=45,
        ha="right"
    )

    plt.yticks(np.arange(len(labels)), labels)

    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")
    plt.title(title)

    threshold = matrix.max() / 2 if matrix.max() else 0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]

            text = f"{value:.2f}" if normalize else f"{int(value)}"

            plt.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black"
            )

    save_plot(output_name)


models = [
    ("confusion_matrix_svm.csv", "SVM"),
    ("confusion_matrix_random_forest.csv", "Random Forest"),
    ("confusion_matrix_dummy_uniform.csv", "Dummy Uniform"),
    ("confusion_matrix_dummy_most_frequent.csv", "Dummy Most Frequent"),
]

for filename, model_name in models:

    plot_confusion_matrix(
        filename,
        f"{model_name} Pooled Confusion Matrix - LOSO",
        f"05_{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    )

    plot_confusion_matrix(
        filename,
        f"{model_name} Normalized Confusion Matrix - LOSO",
        f"06_{model_name.lower().replace(' ', '_')}_normalized_confusion_matrix.png",
        normalize=True
    )


# ============================================================
# 8. PER-EMOTION F1 COMPARISON
# ============================================================

emotion_summary = (
    per_class
    .groupby(["model", "emotion"])["f1_score"]
    .agg(["mean", "std"])
    .reset_index()
)

print("\nPer-emotion F1 summary:")
print(emotion_summary.to_string(index=False))

pivot = emotion_summary.pivot(
    index="emotion",
    columns="model",
    values="mean"
)

pivot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.ylabel("Mean Per-Fold F1")
plt.xlabel("Emotion")
plt.title("Emotion-wise F1 Comparison - LOSO")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Model")
save_plot("07_emotion_wise_f1.png")


# ============================================================
# 9. GENDER-WISE EXPLORATORY RESULTS
# ============================================================

print("\nGender-wise results:")
print(gender.to_string(index=False))

gender.plot(
    x="gender",
    kind="bar",
    figsize=(9, 6)
)

plt.ylabel("Score")
plt.xlabel("Gender")
plt.title("Gender-wise Exploratory Comparison - LOSO")
plt.xticks(rotation=0)
plt.legend(title="Model")
save_plot("08_gender_wise_comparison.png")


# ============================================================
# 10. SAVE PER-EMOTION SUMMARY
# ============================================================

emotion_summary.to_csv(
    OUTPUT_DIR / "emotion_wise_f1_summary.csv",
    index=False
)

print("\nSaved: emotion_wise_f1_summary.csv")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("VISUALIZATION COMPLETED")
print("=" * 65)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nImportant:")
print("- All values are loaded from existing LOSO CSV files.")
print("- Confusion matrices use pooled predictions.")
print("- Emotion-wise F1 uses mean per-fold F1.")
print("- Gender-wise comparison is exploratory only.")
print("- No model was retrained.")
print("- Original result CSV files were not modified.")

print("=" * 65)
