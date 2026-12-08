
import pandas as pd
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "dataset" / "metadata.csv"


# ============================================================
# EXPECTED DATASET CONFIGURATION
# ============================================================

EXPECTED_SPEAKERS = [
    "arfat",
    "chaity",
    "fariba",
    "joy",
    "sadikul",
    "wasima"
]

EXPECTED_EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise"
]

EXPECTED_TOTAL = 1260
EXPECTED_PER_SPEAKER = 210
EXPECTED_PER_EMOTION = 180
EXPECTED_PER_SPEAKER_EMOTION = 30

EXPECTED_GENDER_DISTRIBUTION = {
    "m": 3,
    "f": 3
}

EXPECTED_SENTENCES = 10
EXPECTED_TAKES = 3


# ============================================================
# LOAD DATA
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_PATH}"
    )

df = pd.read_csv(METADATA_PATH)

print("=" * 60)
print("DATASET BALANCE VERIFICATION")
print("=" * 60)

print(f"\nTotal recordings: {len(df)}")


# ============================================================
# REQUIRED COLUMN CHECK
# ============================================================

required_columns = [
    "filename",
    "speaker_id",
    "emotion",
    "gender",
    "sentence_id",
    "take"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# Normalize categorical metadata

df["speaker_id"] = (
    df["speaker_id"].astype(str).str.strip().str.lower()
)

df["emotion"] = (
    df["emotion"].astype(str).str.strip().str.lower()
)

df["gender"] = (
    df["gender"].astype(str).str.strip().str.lower()
)


# ============================================================
# 1. TOTAL RECORDING CHECK
# ============================================================

print("\n[1] TOTAL RECORDING CHECK")

print("Expected:", EXPECTED_TOTAL)
print("Actual:", len(df))

total_pass = len(df) == EXPECTED_TOTAL

print("Result:", "PASS" if total_pass else "FAIL")


# ============================================================
# 2. SPEAKER DISTRIBUTION
# ============================================================

print("\n[2] SPEAKER DISTRIBUTION")

speaker_counts = df["speaker_id"].value_counts().reindex(
    EXPECTED_SPEAKERS,
    fill_value=0
)

print(speaker_counts)

unexpected_speakers = (
    set(df["speaker_id"].unique()) -
    set(EXPECTED_SPEAKERS)
)

speaker_pass = (
    len(unexpected_speakers) == 0
    and (speaker_counts == EXPECTED_PER_SPEAKER).all()
)

print("Unexpected speakers:", sorted(unexpected_speakers))

print("Result:", "PASS" if speaker_pass else "FAIL")


# ============================================================
# 3. EMOTION DISTRIBUTION
# ============================================================

print("\n[3] EMOTION DISTRIBUTION")

emotion_counts = df["emotion"].value_counts().reindex(
    EXPECTED_EMOTIONS,
    fill_value=0
)

print(emotion_counts)

unexpected_emotions = (
    set(df["emotion"].unique()) -
    set(EXPECTED_EMOTIONS)
)

emotion_pass = (
    len(unexpected_emotions) == 0
    and (emotion_counts == EXPECTED_PER_EMOTION).all()
)

print("Unexpected emotions:", sorted(unexpected_emotions))

print("Result:", "PASS" if emotion_pass else "FAIL")


# ============================================================
# 4. SPEAKER × EMOTION DISTRIBUTION
# ============================================================

print("\n[4] SPEAKER × EMOTION DISTRIBUTION")

cross_table = pd.crosstab(
    df["speaker_id"],
    df["emotion"]
).reindex(
    index=EXPECTED_SPEAKERS,
    columns=EXPECTED_EMOTIONS,
    fill_value=0
)

print(cross_table)

speaker_emotion_pass = (
    (cross_table == EXPECTED_PER_SPEAKER_EMOTION)
    .all()
    .all()
)

print(
    "Expected recordings per speaker-emotion pair:",
    EXPECTED_PER_SPEAKER_EMOTION
)

print(
    "Result:",
    "PASS" if speaker_emotion_pass else "FAIL"
)


# ============================================================
# 5. GENDER DISTRIBUTION AND CONSISTENCY
# ============================================================

print("\n[5] GENDER DISTRIBUTION")

gender_counts = df["gender"].value_counts()

print(gender_counts)

speaker_gender = (
    df.groupby("speaker_id")["gender"]
    .nunique()
)

# Each speaker must have exactly one gender label.
# Metadata uses "m" and "f".

gender_consistency_pass = (
    (speaker_gender == 1).all()
    and set(df["gender"].unique()) == {"m", "f"}
)

speaker_gender_mapping = (
    df.groupby("speaker_id")["gender"]
    .first()
)

print("\nGender per speaker:")
print(speaker_gender_mapping)

actual_gender_distribution = (
    speaker_gender_mapping.value_counts().to_dict()
)

gender_distribution_pass = (
    actual_gender_distribution
    == EXPECTED_GENDER_DISTRIBUTION
)

gender_pass = (
    gender_consistency_pass
    and gender_distribution_pass
    and speaker_gender_mapping.index.isin(
        EXPECTED_SPEAKERS
    ).all()
    and len(speaker_gender_mapping) == len(EXPECTED_SPEAKERS)
)

print(
    "\nGender consistency:",
    "PASS" if gender_consistency_pass else "FAIL"
)

print(
    "Expected gender distribution:",
    EXPECTED_GENDER_DISTRIBUTION
)

print(
    "Actual gender distribution:",
    actual_gender_distribution
)

print(
    "Result:",
    "PASS" if gender_pass else "FAIL"
)


# ============================================================
# 6. DUPLICATE FILENAME CHECK
# ============================================================

print("\n[6] DUPLICATE FILENAME CHECK")

duplicate_count = df["filename"].duplicated().sum()

print("Duplicate filenames:", duplicate_count)

duplicate_pass = duplicate_count == 0

print("Result:", "PASS" if duplicate_pass else "FAIL")


# ============================================================
# 7. SENTENCE AND TAKE DISTRIBUTION
# ============================================================

print("\n[7] SENTENCE AND TAKE DISTRIBUTION")

sentence_counts = (
    df.groupby(
        ["speaker_id", "emotion"]
    )["sentence_id"]
    .nunique()
)

take_counts = (
    df.groupby(
        ["speaker_id", "emotion", "sentence_id"]
    )["take"]
    .nunique()
)

sentence_pass = (
    len(sentence_counts) == 42
    and (sentence_counts == EXPECTED_SENTENCES).all()
)

take_pass = (
    len(take_counts) == 420
    and (take_counts == EXPECTED_TAKES).all()
)

print("Unique sentences per speaker-emotion pair:")
print(sentence_counts.to_string())

print("\nUnique takes per sentence:")
print(take_counts.value_counts().sort_index())

print(
    "\nSentence check:",
    "PASS" if sentence_pass else "FAIL"
)

print(
    "Take check:",
    "PASS" if take_pass else "FAIL"
)


# ============================================================
# FINAL VALIDATION
# ============================================================

checks = {
    "Total recordings": total_pass,
    "Speaker distribution": speaker_pass,
    "Emotion distribution": emotion_pass,
    "Speaker-emotion balance": speaker_emotion_pass,
    "Gender distribution and consistency": gender_pass,
    "Duplicate filenames": duplicate_pass,
    "Sentence distribution": sentence_pass,
    "Take distribution": take_pass
}


print("\n" + "=" * 60)
print("FINAL VALIDATION SUMMARY")
print("=" * 60)

for check, result in checks.items():
    print(
        f"{check}: "
        f"{'PASS' if result else 'FAIL'}"
    )

passed = sum(checks.values())
total_checks = len(checks)

print(f"\nPassed: {passed}/{total_checks}")

if all(checks.values()):
    print("\nOVERALL RESULT: PASSED")
else:
    print("\nOVERALL RESULT: FAILED")
    print(
        "Please investigate the failed checks "
        "before model training."
    )
