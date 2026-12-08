
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "features"
    / "speech_only_all_acoustic_features.csv"
)

PLOT_DIR = (
    BASE_DIR
    / "dataset"
    / "features"
    / "plots"
)

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPECTED DATASET CONFIGURATION
# ============================================================

EXPECTED_TOTAL = 1260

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

EXPECTED_PER_SPEAKER = 210
EXPECTED_PER_EMOTION = 180


# ============================================================
# ACOUSTIC FEATURE COLUMNS
# Only these 34 columns will be used.
# Metadata columns are excluded.
# ============================================================

acoustic_features = (
    [f"mfcc_{i}_mean" for i in range(1, 14)]
    + [f"mfcc_{i}_std" for i in range(1, 14)]
    + [
        "pitch_mean",
        "pitch_std",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "zcr_std",
        "centroid_mean",
        "centroid_std"
    ]
)


# ============================================================
# EMOTION COLORS
# Same color for each emotion in every graph.
# ============================================================

emotion_order = EXPECTED_EMOTIONS

emotion_colors = {
    "anger": "#E63946",
    "disgust": "#2A9D8F",
    "fear": "#9B5DE5",
    "happiness": "#F4A261",
    "neutral": "#457B9D",
    "sadness": "#4361EE",
    "surprise": "#F15BB5"
}


# ============================================================
# GENERAL STYLE
# ============================================================

plt.rcParams.update({
    "figure.figsize": (11, 6),
    "figure.dpi": 120,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.family": "DejaVu Sans"
})


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# ============================================================
# LOAD DATA
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SYLHETI DATASET VISUALIZATION")
print("=" * 60)

print("\nDataset loaded successfully.")

print("Total rows:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# DATASET VALIDATION
# ============================================================

required_columns = (
    ["filename", "emotion", "speaker_id"]
    + acoustic_features
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


if len(df) != EXPECTED_TOTAL:
    raise ValueError(
        f"Expected {EXPECTED_TOTAL} recordings, "
        f"but found {len(df)}."
    )


df["emotion"] = (
    df["emotion"].astype(str).str.strip().str.lower()
)

df["speaker_id"] = (
    df["speaker_id"].astype(str).str.strip().str.lower()
)


# Check emotion classes

unexpected_emotions = (
    set(df["emotion"].unique())
    - set(EXPECTED_EMOTIONS)
)

if unexpected_emotions:
    raise ValueError(
        f"Unexpected emotions: {unexpected_emotions}"
    )


if set(df["emotion"].unique()) != set(EXPECTED_EMOTIONS):
    raise ValueError("Some expected emotion classes are missing.")


# Check speaker classes

unexpected_speakers = (
    set(df["speaker_id"].unique())
    - set(EXPECTED_SPEAKERS)
)

if unexpected_speakers:
    raise ValueError(
        f"Unexpected speakers: {unexpected_speakers}"
    )


if set(df["speaker_id"].unique()) != set(EXPECTED_SPEAKERS):
    raise ValueError("Some expected speakers are missing.")


# Check speaker distribution

speaker_counts = df["speaker_id"].value_counts()

if not (speaker_counts == EXPECTED_PER_SPEAKER).all():
    raise ValueError(
        "Speaker distribution is not balanced."
    )


# Check emotion distribution

emotion_counts = (
    df["emotion"]
    .value_counts()
    .reindex(emotion_order, fill_value=0)
)

if not (emotion_counts == EXPECTED_PER_EMOTION).all():
    raise ValueError(
        "Emotion distribution is not balanced."
    )


# Check numerical features

if len(acoustic_features) != 34:
    raise ValueError(
        "Expected exactly 34 acoustic features."
    )


df[acoustic_features] = df[acoustic_features].apply(
    pd.to_numeric,
    errors="coerce"
)

if df[acoustic_features].isnull().any().any():
    raise ValueError(
        "Missing or non-numeric acoustic feature values found."
    )


if not np.isfinite(
    df[acoustic_features].to_numpy()
).all():
    raise ValueError(
        "Infinite acoustic feature values found."
    )


numeric_features = acoustic_features

selected_features = [
    "pitch_mean",
    "rms_mean",
    "zcr_mean",
    "centroid_mean"
]


print("\nDATASET VALIDATION PASSED")

print("Total recordings:", len(df))
print("Total speakers:", df["speaker_id"].nunique())
print("Total emotions:", df["emotion"].nunique())
print("Total acoustic features:", len(numeric_features))

print("\nSpeaker distribution:")
print(speaker_counts.reindex(EXPECTED_SPEAKERS))

print("\nEmotion distribution:")
print(emotion_counts)


# ============================================================
# 1. EMOTION DISTRIBUTION
# ============================================================

print("\n[1] Generating emotion distribution...")

plt.figure(figsize=(10, 6))

bars = plt.bar(
    emotion_counts.index,
    emotion_counts.values,
    color=[
        emotion_colors[e] for e in emotion_order
    ],
    edgecolor="black",
    linewidth=0.7,
    width=0.65
)

plt.title(
    "Distribution of Sylheti Emotion Dataset",
    fontweight="bold"
)

plt.xlabel("Emotion")
plt.ylabel("Number of Recordings")

plt.grid(axis="y", alpha=0.25)

for bar in bars:

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        str(int(bar.get_height())),
        ha="center",
        fontweight="bold"
    )

save_plot("emotion_distribution.png")


# ============================================================
# 2. ACOUSTIC FEATURE BOXPLOTS BY EMOTION
# ============================================================

print("\n[2] Generating acoustic feature boxplots...")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

axes = axes.flatten()

for i, feature in enumerate(selected_features):

    data = [
        df.loc[
            df["emotion"] == emotion,
            feature
        ].dropna()

        for emotion in emotion_order
    ]

    bp = axes[i].boxplot(
        data,
        patch_artist=True,
        tick_labels=emotion_order,
        showfliers=False
    )

    for patch, emotion in zip(
        bp["boxes"],
        emotion_order
    ):

        patch.set_facecolor(
            emotion_colors[emotion]
        )

        patch.set_alpha(0.8)
        patch.set_edgecolor("black")

    for median in bp["medians"]:

        median.set_color("black")
        median.set_linewidth(2)

    axes[i].set_title(
        feature.replace("_", " ").title(),
        fontweight="bold"
    )

    axes[i].set_xlabel("Emotion")
    axes[i].set_ylabel(feature)

    axes[i].grid(
        axis="y",
        alpha=0.25
    )

    axes[i].tick_params(
        axis="x",
        rotation=25
    )


plt.suptitle(
    "Acoustic Feature Distribution Across Emotions",
    fontsize=16,
    fontweight="bold"
)

save_plot("acoustic_feature_boxplots.png")


# ============================================================
# 3. MFCC EMOTION HEATMAP
# ============================================================

print("\n[3] Generating MFCC emotion heatmap...")

mfcc_features = [
    f"mfcc_{i}_mean"
    for i in range(1, 14)
]

mfcc_means = (
    df.groupby("emotion")[mfcc_features]
    .mean()
    .reindex(emotion_order)
)

plt.figure(figsize=(13, 6))

plt.imshow(
    mfcc_means.values,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(
    label="Mean MFCC Value"
)

plt.xticks(
    range(len(mfcc_features)),
    mfcc_features,
    rotation=45
)

plt.yticks(
    range(len(emotion_order)),
    emotion_order
)

plt.title(
    "MFCC Feature Patterns Across Emotions",
    fontweight="bold"
)

plt.xlabel("MFCC Features")
plt.ylabel("Emotion")

save_plot("mfcc_emotion_heatmap.png")


# ============================================================
# 4. ALL FEATURE PROFILES BY EMOTION
# ============================================================

print("\n[4] Generating acoustic feature profile heatmap...")

emotion_feature_means = (
    df.groupby("emotion")[numeric_features]
    .mean()
    .reindex(emotion_order)
)

scaler = StandardScaler()

standardized_means = scaler.fit_transform(
    emotion_feature_means
)

plt.figure(figsize=(18, 7))

plt.imshow(
    standardized_means,
    aspect="auto",
    cmap="coolwarm",
    vmin=-2,
    vmax=2
)

plt.colorbar(
    label="Standardized Mean Feature Value"
)

plt.yticks(
    range(len(emotion_order)),
    emotion_order
)

plt.xticks(
    range(len(numeric_features)),
    numeric_features,
    rotation=90
)

plt.title(
    "Standardized Acoustic Feature Profiles by Emotion",
    fontweight="bold"
)

plt.xlabel("Acoustic Features")
plt.ylabel("Emotion")

save_plot("emotion_feature_profile_heatmap.png")


# ============================================================
# 5. PCA VISUALIZATION BY EMOTION
# ============================================================

print("\n[5] Generating PCA visualization...")

X = df[numeric_features].values

X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

df["PC1"] = X_pca[:, 0]
df["PC2"] = X_pca[:, 1]

plt.figure(figsize=(11, 8))

for emotion in emotion_order:

    subset = df[
        df["emotion"] == emotion
    ]

    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        color=emotion_colors[emotion],
        label=emotion,
        alpha=0.75,
        s=38,
        edgecolors="white",
        linewidths=0.3
    )


variance = (
    pca.explained_variance_ratio_ * 100
)

plt.title(
    "PCA Visualization of Sylheti Emotion Features",
    fontweight="bold"
)

plt.xlabel(
    f"PC1 ({variance[0]:.2f}% variance)"
)

plt.ylabel(
    f"PC2 ({variance[1]:.2f}% variance)"
)

plt.legend(
    title="Emotion",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.grid(alpha=0.2)

print("\nPCA explained variance:")

print(f"PC1: {variance[0]:.2f}%")
print(f"PC2: {variance[1]:.2f}%")

print(
    f"Combined: {variance.sum():.2f}%"
)

save_plot("pca_emotion_visualization.png")


# ============================================================
# 6. EMOTION-WISE ACOUSTIC FEATURE COMPARISON
# ============================================================

print("\n[6] Generating emotion-wise feature comparison...")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

axes = axes.flatten()

for i, feature in enumerate(selected_features):

    means = (
        df.groupby("emotion")[feature]
        .mean()
        .reindex(emotion_order)
    )

    axes[i].bar(
        emotion_order,
        means.values,
        color=[
            emotion_colors[e] for e in emotion_order
        ],
        edgecolor="black",
        linewidth=0.5
    )

    axes[i].set_title(
        f"Mean {feature.replace('_', ' ').title()} by Emotion",
        fontweight="bold"
    )

    axes[i].set_xlabel("Emotion")
    axes[i].set_ylabel("Mean Value")

    axes[i].tick_params(
        axis="x",
        rotation=25
    )

    axes[i].grid(
        axis="y",
        alpha=0.25
    )


plt.suptitle(
    "Emotion-Wise Acoustic Feature Comparison",
    fontsize=16,
    fontweight="bold"
)

save_plot(
    "emotion_acoustic_feature_comparison.png"
)


# ============================================================
# COMPLETION
# ============================================================

generated_plots = [
    "emotion_distribution.png",
    "acoustic_feature_boxplots.png",
    "mfcc_emotion_heatmap.png",
    "emotion_feature_profile_heatmap.png",
    "pca_emotion_visualization.png",
    "emotion_acoustic_feature_comparison.png"
]

print("\n" + "=" * 60)

print("EMOTION-BASED VISUALIZATION COMPLETED")

print("=" * 60)

print("\nTotal recordings:", len(df))

print("Total speakers:", df["speaker_id"].nunique())

print("Total emotion classes:", len(emotion_order))

print("Total acoustic features:", len(numeric_features))

print("\nGenerated plots:")

for filename in generated_plots:

    plot_path = PLOT_DIR / filename

    if plot_path.exists():
        print(f"[OK] {filename}")
    else:
        print(f"[MISSING] {filename}")

print("\nSaved in:", PLOT_DIR)
