
import pandas as pd
import numpy as np

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load dataset
df = pd.read_csv(
    "dataset/features/speech_only_all_acoustic_features.csv"
)

metadata_columns = [
    "filename", "speaker_id", "emotion",
    "gender", "sentence_id", "take"
]

all_features = [
    col for col in df.columns
    if col not in metadata_columns
]

# Define feature groups
mfcc_features = [
    col for col in all_features
    if col.startswith("mfcc_")
]

prosodic_features = [
    col for col in all_features
    if col in [
        "pitch_mean", "pitch_std",
        "rms_mean", "rms_std",
        "zcr_mean", "zcr_std",
        "centroid_mean", "centroid_std"
    ]
]

feature_groups = {
    "MFCC Only": mfcc_features,
    "Prosodic Only": prosodic_features,
    "All Features": all_features
}

y = df["emotion"]
groups = df["speaker_id"]

logo = LeaveOneGroupOut()

results = []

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
    )
}

print("Total recordings:", len(df))
print("MFCC features:", len(mfcc_features))
print("Prosodic features:", len(prosodic_features))
print("All features:", len(all_features))

print("\n" + "=" * 65)
print("LOSO FEATURE GROUP COMPARISON")
print("=" * 65)

for group_name, selected_features in feature_groups.items():

    X = df[selected_features]

    for model_name, model in models.items():

        fold_accuracy = []
        fold_f1 = []

        for train_idx, test_idx in logo.split(X, y, groups):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            fold_accuracy.append(
                accuracy_score(y_test, predictions)
            )

            fold_f1.append(
                f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            )

        results.append({
            "Feature Group": group_name,
            "Model": model_name,
            "Accuracy": np.mean(fold_accuracy),
            "Accuracy Std": np.std(fold_accuracy),
            "Macro-F1": np.mean(fold_f1),
            "Macro-F1 Std": np.std(fold_f1)
        })

        print(f"\n{group_name} - {model_name}")
        print(
            f"Accuracy: {np.mean(fold_accuracy):.4f} "
            f"+/- {np.std(fold_accuracy):.4f}"
        )
        print(
            f"Macro-F1: {np.mean(fold_f1):.4f} "
            f"+/- {np.std(fold_f1):.4f}"
        )

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

result_df = pd.DataFrame(results)

print(
    result_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Accuracy Std": "{:.4f}".format,
            "Macro-F1": "{:.4f}".format,
            "Macro-F1 Std": "{:.4f}".format
        }
    )
)

print("\nExperiment completed. No files saved.")
