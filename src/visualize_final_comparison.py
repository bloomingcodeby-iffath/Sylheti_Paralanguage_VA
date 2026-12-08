
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "features"
    / "model_results"
)

HOLDOUT_DIR = RESULTS_DIR / "Stratified_80_20_1260"
CV_DIR = RESULTS_DIR / "Stratified_5Fold_CV_1260"
LOSO_DIR = RESULTS_DIR / "LOSO_6_speakers_1260"
NESTED_DIR = RESULTS_DIR / "LOSO_Nested_Tuning_1260"

OUTPUT_DIR = RESULTS_DIR / "Final_Comparison_1260"


# ============================================================
# 2. SAFE OUTPUT DIRECTORY
# ============================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory already exists and is not empty:\n{OUTPUT_DIR}\n"
        "Please preserve existing results and choose a new folder."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD RESULT FILES
# ============================================================

holdout = pd.read_csv(HOLDOUT_DIR / "model_summary.csv")

cv = pd.read_csv(CV_DIR / "model_summary.csv")

loso = pd.read_csv(LOSO_DIR / "loso_model_summary.csv")

nested = pd.read_csv(
    NESTED_DIR / "nested_loso_model_summary.csv"
)

loso_folds = pd.read_csv(
    LOSO_DIR / "loso_fold_metrics.csv"
)

nested_folds = pd.read_csv(
    NESTED_DIR / "nested_loso_fold_metrics.csv"
)

nested_per_class = pd.read_csv(
    NESTED_DIR / "nested_loso_per_class_report.csv"
)


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = {
    "holdout": (holdout, {"model", "accuracy", "macro_f1"}),
    "cv": (
        cv,
        {
            "model",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
        },
    ),
    "loso": (
        loso,
        {
            "model",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
        },
    ),
    "nested": (
        nested,
        {
            "model",
            "accuracy_mean",
            "accuracy_std",
            "macro_f1_mean",
            "macro_f1_std",
        },
    ),
    "loso_folds": (
        loso_folds,
        {"test_speaker", "model", "accuracy", "macro_f1"},
    ),
    "nested_folds": (
        nested_folds,
        {"test_speaker", "model", "accuracy", "macro_f1"},
    ),
    "nested_per_class": (
        nested_per_class,
        {"model", "emotion", "f1_score"},
    ),
}

for name, (data, required) in required_columns.items():
    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )

print("All input files loaded and validated successfully.")


# ============================================================
# 5. HELPER FUNCTIONS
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


def get_row(data, model_name):
    selected = data[data["model"] == model_name]

    if len(selected) != 1:
        raise ValueError(
            f"Expected one row for model: {model_name}"
        )

    return selected.iloc[0]


def grouped_metric_plot(
    data,
    models,
    metric,
    std_column,
    title,
    ylabel,
    filename,
    value_columns
):
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    for index, (label, column, std_col) in enumerate(value_columns):
        values = [
            get_row(data, model)[column]
            for model in models
        ]

        errors = None

        if std_col is not None:
            errors = [
                get_row(data, model)[std_col]
                for model in models
            ]

        positions = x + (index - 0.5) * width

        bars = ax.bar(
            positions,
            values,
            width,
            yerr=errors,
            capsize=4,
            label=label
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8
        )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_plot(filename)


# ============================================================
# 6. FINAL COMPARISON SUMMARY CSV
# ============================================================

comparison_rows = []

for _, row in holdout.iterrows():
    comparison_rows.append({
        "experiment": "Stratified 80:20 Hold-out",
        "model": row["model"],
        "accuracy_mean": row["accuracy"],
        "accuracy_std": np.nan,
        "macro_f1_mean": row["macro_f1"],
        "macro_f1_std": np.nan,
        "evaluation_type": "Sample-level"
    })


for _, row in cv.iterrows():
    comparison_rows.append({
        "experiment": "Stratified 5-Fold CV",
        "model": row["model"],
        "accuracy_mean": row["accuracy_mean"],
        "accuracy_std": row["accuracy_std"],
        "macro_f1_mean": row["macro_f1_mean"],
        "macro_f1_std": row["macro_f1_std"],
        "evaluation_type": "Sample-level"
    })


for _, row in loso.iterrows():
    comparison_rows.append({
        "experiment": "LOSO Baseline",
        "model": row["model"],
        "accuracy_mean": row["accuracy_mean"],
        "accuracy_std": row["accuracy_std"],
        "macro_f1_mean": row["macro_f1_mean"],
        "macro_f1_std": row["macro_f1_std"],
        "evaluation_type": "Speaker-independent"
    })


for _, row in nested.iterrows():
    comparison_rows.append({
        "experiment": "LOSO Nested Tuning",
        "model": row["model"],
        "accuracy_mean": row["accuracy_mean"],
        "accuracy_std": row["accuracy_std"],
        "macro_f1_mean": row["macro_f1_mean"],
        "macro_f1_std": row["macro_f1_std"],
        "evaluation_type": "Speaker-independent"
    })


comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUTPUT_DIR / "final_model_comparison.csv",
    index=False
)

print("Saved: final_model_comparison.csv")


# ============================================================
# 7. FIGURE 1: STRATIFIED 80:20 HOLD-OUT
# ============================================================

holdout_models = [
    "SVM",
    "Random Forest",
    "Dummy Uniform",
    "Dummy Most Frequent"
]

x = np.arange(len(holdout_models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

accuracy_values = [
    get_row(holdout, model)["accuracy"]
    for model in holdout_models
]

f1_values = [
    get_row(holdout, model)["macro_f1"]
    for model in holdout_models
]

bars1 = ax.bar(
    x - width / 2,
    accuracy_values,
    width,
    label="Accuracy"
)

bars2 = ax.bar(
    x + width / 2,
    f1_values,
    width,
    label="Macro-F1"
)

ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=8)

ax.set_title(
    "Stratified 80:20 Hold-out Performance",
    fontsize=13,
    fontweight="bold"
)

ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(holdout_models)
ax.set_ylim(0, 0.8)
ax.grid(axis="y", alpha=0.25)
ax.legend()

save_plot("01_stratified_80_20_comparison.png")


# ============================================================
# 8. FIGURE 2: STRATIFIED 5-FOLD CROSS-VALIDATION
# ============================================================

cv_models = [
    "SVM",
    "Random Forest",
    "Dummy Uniform",
    "Dummy Most Frequent"
]

grouped_metric_plot(
    cv,
    cv_models,
    "accuracy",
    "accuracy_std",
    "Stratified 5-Fold CV: Accuracy",
    "Mean Accuracy",
    "02_stratified_5fold_accuracy.png",
    [
        ("Accuracy", "accuracy_mean", "accuracy_std")
    ]
)

grouped_metric_plot(
    cv,
    cv_models,
    "macro_f1",
    "macro_f1_std",
    "Stratified 5-Fold CV: Macro-F1",
    "Mean Macro-F1",
    "03_stratified_5fold_macro_f1.png",
    [
        ("Macro-F1", "macro_f1_mean", "macro_f1_std")
    ]
)


# ============================================================
# 9. FIGURE 3: LOSO BASELINE
# ============================================================

loso_models = [
    "SVM",
    "Random Forest",
    "Dummy Uniform",
    "Dummy Most Frequent"
]

grouped_metric_plot(
    loso,
    loso_models,
    "accuracy",
    "accuracy_std",
    "LOSO Baseline: Accuracy",
    "Mean Accuracy",
    "04_loso_baseline_accuracy.png",
    [
        ("Accuracy", "accuracy_mean", "accuracy_std")
    ]
)

grouped_metric_plot(
    loso,
    loso_models,
    "macro_f1",
    "macro_f1_std",
    "LOSO Baseline: Macro-F1",
    "Mean Macro-F1",
    "05_loso_baseline_macro_f1.png",
    [
        ("Macro-F1", "macro_f1_mean", "macro_f1_std")
    ]
)


# ============================================================
# 10. FIGURE 4: NESTED LOSO BASELINE VS TUNED
# ============================================================

nested_models = [
    "SVM Baseline",
    "SVM Tuned",
    "Random Forest Baseline",
    "Random Forest Tuned"
]

x = np.arange(len(nested_models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

accuracy_values = [
    get_row(nested, model)["accuracy_mean"]
    for model in nested_models
]

accuracy_errors = [
    get_row(nested, model)["accuracy_std"]
    for model in nested_models
]

f1_values = [
    get_row(nested, model)["macro_f1_mean"]
    for model in nested_models
]

f1_errors = [
    get_row(nested, model)["macro_f1_std"]
    for model in nested_models
]

bars1 = ax.bar(
    x - width / 2,
    accuracy_values,
    width,
    yerr=accuracy_errors,
    capsize=4,
    label="Accuracy"
)

bars2 = ax.bar(
    x + width / 2,
    f1_values,
    width,
    yerr=f1_errors,
    capsize=4,
    label="Macro-F1"
)

ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=8)

ax.set_title(
    "Nested LOSO: Baseline vs Tuned Models",
    fontsize=13,
    fontweight="bold"
)

ax.set_ylabel("Mean Score")
ax.set_xticks(x)
ax.set_xticklabels(nested_models, rotation=15)
ax.set_ylim(0, 0.4)
ax.grid(axis="y", alpha=0.25)
ax.legend()

save_plot("06_nested_loso_baseline_vs_tuned.png")


# ============================================================
# 11. FIGURE 5: SPEAKER-WISE LOSO MACRO-F1
# ============================================================

speaker_order = [
    "arfat",
    "chaity",
    "fariba",
    "joy",
    "sadikul",
    "wasima"
]

speaker_models = [
    "SVM Baseline",
    "SVM Tuned",
    "Random Forest Baseline",
    "Random Forest Tuned"
]

speaker_data = nested_folds.pivot(
    index="test_speaker",
    columns="model",
    values="macro_f1"
)

speaker_data = speaker_data.reindex(speaker_order)

speaker_data.to_csv(
    OUTPUT_DIR / "speaker_wise_metrics.csv"
)

ax = speaker_data[speaker_models].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.set_title(
    "Speaker-wise Macro-F1: Nested LOSO",
    fontsize=13,
    fontweight="bold"
)

ax.set_xlabel("Held-out Speaker")
ax.set_ylabel("Macro-F1")
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.25)
ax.legend(title="Model")

plt.xticks(rotation=0)

save_plot("07_speaker_wise_loso_macro_f1.png")


# ============================================================
# 12. FIGURE 6: EMOTION-WISE F1
# ============================================================

emotion_order = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]

emotion_models = [
    "SVM Baseline",
    "SVM Tuned"
]

emotion_data = nested_per_class[
    nested_per_class["model"].isin(emotion_models)
].groupby(
    ["emotion", "model"]
)["f1_score"].mean().unstack()

emotion_data = emotion_data.reindex(emotion_order)

emotion_data.to_csv(
    OUTPUT_DIR / "emotion_wise_metrics.csv"
)

ax = emotion_data[emotion_models].plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.set_title(
    "Emotion-wise F1: SVM Baseline vs Tuned SVM (Nested LOSO)",
    fontsize=13,
    fontweight="bold"
)

ax.set_xlabel("Emotion")
ax.set_ylabel("Mean F1-score")
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.25)
ax.legend(title="Model")

plt.xticks(rotation=25)

save_plot("08_emotion_wise_nested_loso_f1.png")


# ============================================================
# 13. TUNING IMPROVEMENT SUMMARY
# ============================================================

improvement_rows = []

for model_name in ["SVM", "Random Forest"]:

    baseline = get_row(
        nested,
        f"{model_name} Baseline"
    )

    tuned = get_row(
        nested,
        f"{model_name} Tuned"
    )

    improvement_rows.append({
        "model": model_name,
        "baseline_accuracy": baseline["accuracy_mean"],
        "tuned_accuracy": tuned["accuracy_mean"],
        "accuracy_improvement": (
            tuned["accuracy_mean"] - baseline["accuracy_mean"]
        ),
        "baseline_macro_f1": baseline["macro_f1_mean"],
        "tuned_macro_f1": tuned["macro_f1_mean"],
        "macro_f1_improvement": (
            tuned["macro_f1_mean"] - baseline["macro_f1_mean"]
        )
    })

improvement_df = pd.DataFrame(improvement_rows)

improvement_df.to_csv(
    OUTPUT_DIR / "nested_loso_tuning_improvement.csv",
    index=False
)


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

png_files = list(OUTPUT_DIR.glob("*.png"))
csv_files = list(OUTPUT_DIR.glob("*.csv"))

print("\n" + "=" * 60)
print("FINAL COMPARISON AND VISUALIZATION COMPLETED")
print("=" * 60)

print(f"Output directory: {OUTPUT_DIR}")
print(f"Total PNG figures: {len(png_files)}")
print(f"Total CSV files: {len(csv_files)}")

print("\nGenerated PNG files:")

for file in sorted(png_files):
    print(" -", file.name)

print("\nGenerated CSV files:")

for file in sorted(csv_files):
    print(" -", file.name)

if len(png_files) != 8:
    raise RuntimeError("Expected exactly 8 PNG figures.")

if len(csv_files) != 4:
    raise RuntimeError("Expected exactly 4 CSV files.")

print("\nAll output validation checks passed!")
