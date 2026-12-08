
import pandas as pd
import numpy as np

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

# Load dataset
df = pd.read_csv(
    "dataset/features/speech_only_all_acoustic_features.csv"
)

metadata_columns = [
    "filename", "speaker_id", "emotion",
    "gender", "sentence_id", "take"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X = df[feature_columns]
y = df["emotion"]
groups = df["speaker_id"]

logo = LeaveOneGroupOut()

fold_importances = []

print("Total recordings:", len(df))
print("Total features:", len(feature_columns))

print("\n" + "=" * 60)
print("LOSO PERMUTATION IMPORTANCE")
print("=" * 60)

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    test_speaker = groups.iloc[test_idx].iloc[0]

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    fold_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": result.importances_mean
    })

    fold_importances.append(fold_df)

    print(
        f"\nFold {fold}: Test speaker = {test_speaker}"
    )
    print(
        "Baseline Macro-F1:",
        round(
            f1_score(
                y_test,
                model.predict(X_test),
                average="macro",
                zero_division=0
            ),
            4
        )
    )

# Average importance across six folds
all_importances = pd.concat(
    fold_importances,
    ignore_index=True
)

summary = (
    all_importances
    .groupby("Feature")["Importance"]
    .agg(["mean", "std"])
    .sort_values("mean", ascending=False)
)

print("\n" + "=" * 60)
print("TOP 20 LOSO PERMUTATION FEATURES")
print("=" * 60)

print(
    summary.head(20).to_string(
        formatters={
            "mean": "{:.5f}".format,
            "std": "{:.5f}".format
        }
    )
)

print("\nAnalysis completed. No files saved.")
