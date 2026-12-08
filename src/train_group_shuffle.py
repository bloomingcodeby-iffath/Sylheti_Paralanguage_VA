
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load dataset
df = pd.read_csv(
    "dataset/features/speech_only_all_acoustic_features.csv"
)

print("Total recordings:", len(df))
print("Total speakers:", df["speaker_id"].nunique())

# Select acoustic features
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

# Group Shuffle Split
gss = GroupShuffleSplit(
    n_splits=5,
    test_size=2/6,
    random_state=42
)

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

results = {name: [] for name in models}

print("\n" + "=" * 60)
print("GROUP SHUFFLE SPLIT - 5 ITERATIONS")
print("=" * 60)

for fold, (train_idx, test_idx) in enumerate(
    gss.split(X, y, groups), start=1
):

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    train_speakers = set(groups.iloc[train_idx])
    test_speakers = set(groups.iloc[test_idx])

    print(f"\nFold {fold}")
    print("Training speakers:", sorted(train_speakers))
    print("Testing speakers:", sorted(test_speakers))
    print("Training recordings:", len(train_idx))
    print("Testing recordings:", len(test_idx))

    for name, model in models.items():

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        results[name].append((accuracy, macro_f1))

        print(
            f"{name}: Accuracy={accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )

print("\n" + "=" * 60)
print("FINAL GROUP SHUFFLE RESULTS")
print("=" * 60)

for name, scores in results.items():

    accuracies = [score[0] for score in scores]
    f1_scores = [score[1] for score in scores]

    print(f"\n{name}")
    print(
        f"Mean Accuracy: {np.mean(accuracies):.4f} "
        f"({np.mean(accuracies)*100:.2f}%)"
    )
    print(f"Accuracy Std: {np.std(accuracies):.4f}")
    print(f"Mean Macro-F1: {np.mean(f1_scores):.4f}")
    print(f"Macro-F1 Std: {np.std(f1_scores):.4f}")

print("\nExperiment completed.")
