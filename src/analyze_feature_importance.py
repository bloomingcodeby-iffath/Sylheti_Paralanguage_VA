
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv(
    "dataset/features/speech_only_all_acoustic_features.csv"
)

print("Total recordings:", len(df))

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

print("Total acoustic features:", len(feature_columns))

# Train Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf.fit(X, y)

# Feature importance
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 60)
print("TOP 20 ACOUSTIC FEATURES")
print("=" * 60)

print(
    importance_df.head(20).to_string(
        index=False,
        formatters={"Importance": "{:.5f}".format}
    )
)

print("\n" + "=" * 60)
print("BOTTOM 10 ACOUSTIC FEATURES")
print("=" * 60)

print(
    importance_df.tail(10).to_string(
        index=False,
        formatters={"Importance": "{:.5f}".format}
    )
)

print("\nAnalysis completed.")
