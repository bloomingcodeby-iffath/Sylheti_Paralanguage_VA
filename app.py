from pathlib import Path

import gradio as gr
import joblib
import librosa
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "sylheti_rf_80_20.joblib"

PLOTS_DIR = BASE_DIR / "dataset" / "features" / "plots"

RESULTS_DIR = (
    BASE_DIR
    / "dataset"
    / "features"
    / "model_results"
    / "Stratified_80_20_1260"
)


# ============================================================
# 2. LOAD EXPORTED MODEL
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]

FEATURE_COLUMNS = bundle["feature_columns"]

EMOTIONS = bundle["emotions"]

SAMPLE_RATE = bundle["sample_rate"]

N_MFCC = bundle["n_mfcc"]

N_FFT = bundle["n_fft"]

HOP_LENGTH = bundle["hop_length"]

PITCH_MIN = bundle["pitch_min"]

PITCH_MAX = bundle["pitch_max"]


# ============================================================
# 3. FEATURE EXTRACTION FOR UPLOADED AUDIO
# ============================================================

def extract_uploaded_audio_features(audio_path):

    if not audio_path:
        raise ValueError("Please upload an audio file.")

    y, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("The uploaded audio is empty.")

    if len(y) < N_FFT:
        raise ValueError("Audio is too short for feature extraction.")

    if not np.all(np.isfinite(y)):
        raise ValueError("Audio contains invalid numerical values.")

    features = {}

    # --------------------------------------------------------
    # MFCC: 13 coefficients, mean and standard deviation
    # --------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):

        features[f"mfcc_{i+1}_mean"] = float(
            np.mean(mfcc[i])
        )

        features[f"mfcc_{i+1}_std"] = float(
            np.std(mfcc[i])
        )

    # --------------------------------------------------------
    # Pitch: YIN
    # --------------------------------------------------------

    pitch = librosa.yin(
        y,
        fmin=PITCH_MIN,
        fmax=PITCH_MAX,
        sr=sr,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    valid_pitch = pitch[
        np.isfinite(pitch)
        & (pitch >= PITCH_MIN)
        & (pitch <= PITCH_MAX)
    ]

    if len(valid_pitch) == 0:
        raise ValueError(
            "No valid pitch frames detected. "
            "Please try another speech recording."
        )

    features["pitch_mean"] = float(np.mean(valid_pitch))

    features["pitch_std"] = float(np.std(valid_pitch))

    # --------------------------------------------------------
    # RMS Energy
    # --------------------------------------------------------

    rms = librosa.feature.rms(
        y=y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )[0]

    features["rms_mean"] = float(np.mean(rms))

    features["rms_std"] = float(np.std(rms))

    # --------------------------------------------------------
    # Zero Crossing Rate
    # --------------------------------------------------------

    zcr = librosa.feature.zero_crossing_rate(
        y=y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )[0]

    features["zcr_mean"] = float(np.mean(zcr))

    features["zcr_std"] = float(np.std(zcr))

    # --------------------------------------------------------
    # Spectral Centroid
    # --------------------------------------------------------

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )[0]

    features["centroid_mean"] = float(np.mean(centroid))

    features["centroid_std"] = float(np.std(centroid))

    # --------------------------------------------------------
    # Validate exact feature order and numerical values
    # --------------------------------------------------------

    feature_df = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    if not np.all(np.isfinite(feature_df.to_numpy())):
        raise ValueError(
            "Feature extraction produced invalid numerical values."
        )

    return feature_df


# ============================================================
# 4. EMOTION PREDICTION
# ============================================================

def predict_emotion(audio_path):

    try:

        feature_df = extract_uploaded_audio_features(audio_path)

        prediction = model.predict(feature_df)[0]

        probabilities = model.predict_proba(feature_df)[0]

        classes = model.classes_

        scores_df = pd.DataFrame({
            "Emotion": classes,
            "Model score (%)": np.round(probabilities * 100, 2)
        })

        scores_df = scores_df.sort_values(
            by="Model score (%)",
            ascending=False
        ).reset_index(drop=True)

        return str(prediction), scores_df

    except Exception as error:

        error_message = f"Prediction failed: {error}"

        return error_message, pd.DataFrame(
            columns=["Emotion", "Model score (%)"]
        )


# ============================================================
# 5. LOAD EXISTING RESEARCH RESULTS
# ============================================================

def load_csv(filename):

    file_path = RESULTS_DIR / filename

    if file_path.exists():

        return pd.read_csv(file_path)

    return pd.DataFrame({
        "Information": [f"File not found: {filename}"]
    })


# ============================================================
# 6. LOAD EXISTING VISUALIZATIONS
# ============================================================

PLOT_FILES = [
    "emotion_distribution.png",
    "acoustic_feature_boxplots.png",
    "mfcc_emotion_heatmap.png",
    "emotion_feature_profile_heatmap.png",
    "pca_emotion_visualization.png",
    "emotion_acoustic_feature_comparison.png",
    "feature_correlation_heatmap.png",
    "speaker_feature_comparison.png"
]

gallery_items = []

for filename in PLOT_FILES:

    image_path = PLOTS_DIR / filename

    if image_path.exists():

        caption = filename.replace(".png", "").replace("_", " ").title()

        gallery_items.append((str(image_path), caption))


# ============================================================
# 7. GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="Sylheti Paralanguage-Aware Virtual Assistant"
) as demo:

    gr.Markdown(
        """
        # Sylheti Paralanguage-Aware Virtual Assistant

        ### Bridging the Emotion Gap in a Low-Resource Language

        A research demonstration of speech-based emotion
        classification for Sylheti language.
        """
    )

    # --------------------------------------------------------
    # TAB 1: EMOTION PREDICTION
    # --------------------------------------------------------

    with gr.Tab("Emotion Prediction"):

        gr.Markdown(
            """
            Upload a Sylheti speech recording to explore
            the model's predicted emotional category.

            **Supported input:** Audio file
            """
        )

        audio_input = gr.Audio(
            type="filepath",
            label="Upload Sylheti Speech"
        )

        predict_button = gr.Button(
            "Predict Emotion",
            variant="primary"
        )

        prediction_output = gr.Textbox(
            label="Predicted Emotion",
            interactive=False
        )

        scores_output = gr.Dataframe(
            headers=["Emotion", "Model score (%)"],
            label="Emotion Class Scores",
            interactive=False
        )

        predict_button.click(
            fn=predict_emotion,
            inputs=audio_input,
            outputs=[
                prediction_output,
                scores_output
            ]
        )

        gr.Markdown(
            """
            **Note:** These scores are the Random Forest model's
            predicted class probabilities. They should not be
            interpreted as calibrated confidence or certainty.
            """
        )

    # --------------------------------------------------------
    # TAB 2: DATASET OVERVIEW
    # --------------------------------------------------------

    with gr.Tab("Dataset Overview"):

        gr.Markdown(
            """
            ## Dataset Summary

            | Dataset property | Value |
            |---|---:|
            | Total recordings | 1,260 |
            | Number of speakers | 6 |
            | Number of emotion classes | 7 |
            | Recordings per speaker | 210 |
            | Recordings per emotion | 180 |
            | Recordings per speaker-emotion pair | 30 |
            | Sentences | 10 |
            | Takes per sentence | 3 |

            ### Emotion Categories

            - Anger
            - Disgust
            - Fear
            - Happiness
            - Neutral
            - Sadness
            - Surprise

            ### Acoustic Features

            The system extracts 34 numerical acoustic features:

            - 26 MFCC statistical features
            - 2 YIN pitch features
            - 2 RMS energy features
            - 2 Zero Crossing Rate features
            - 2 Spectral Centroid features
            """
        )

    # --------------------------------------------------------
    # TAB 3: VISUALIZATIONS
    # --------------------------------------------------------

    with gr.Tab("Visualizations"):

        gr.Markdown(
            """
            ## Dataset and Acoustic Feature Analysis

            These visualizations were generated during
            the research and dataset analysis stages.
            """
        )

        if gallery_items:

            gr.Gallery(
                value=gallery_items,
                label="Research Visualizations",
                columns=2,
                height="auto",
                object_fit="contain"
            )

        else:

            gr.Markdown(
                "No visualization images were found in the plots folder."
            )

    # --------------------------------------------------------
    # TAB 4: MODEL EVALUATION
    # --------------------------------------------------------

    with gr.Tab("Model Evaluation"):

        gr.Markdown(
            """
            ## Stratified 80:20 Evaluation

            **Random Forest**

            - Accuracy: 65.08%
            - Macro-F1 Score: 0.6460
            - Training recordings: 1,008
            - Testing recordings: 252

            The 80:20 split is speaker-dependent:
            recordings from the same speakers may appear
            in both training and testing sets.
            Therefore, this result does not represent
            unseen-speaker generalization.
            """
        )

        gr.Markdown("### Model Comparison")

        gr.Dataframe(
            value=load_csv("model_summary.csv"),
            label="Model Summary",
            interactive=False
        )

        gr.Markdown("### Per-Class Performance")

        gr.Dataframe(
            value=load_csv("per_class_report.csv"),
            label="Per-Class Classification Report",
            interactive=False
        )

        gr.Markdown("### Random Forest Confusion Matrix")

        gr.Dataframe(
            value=load_csv("confusion_matrix_random_forest.csv"),
            label="Random Forest Confusion Matrix",
            interactive=False
        )

    # --------------------------------------------------------
    # TAB 5: ABOUT RESEARCH
    # --------------------------------------------------------

    with gr.Tab("About Research"):

        gr.Markdown(
            """
            ## About the Project

            **Project Title:**

            Sylheti Paralanguage-Aware Virtual Assistant:
            Bridging the Emotion Gap in a Low-Resource Language.

            ### Research Objective

            This research explores speech-based emotion
            classification for Sylheti, a low-resource language.

            It investigates whether acoustic characteristics
            of speech can help identify emotional states.

            ### Current Research Stage

            The current implementation is a preliminary
            seven-class speech emotion classification system.

            It is a foundation for a future emotion-aware
            Sylheti Virtual Assistant, not a complete
            conversational assistant.

            ### Important Limitation

            The dataset contains six speakers. The substantial
            performance drop in Leave-One-Speaker-Out evaluation
            indicates that generalization to unseen speakers
            remains a major research challenge.

            ### Technologies

            - Python
            - Librosa
            - NumPy
            - Pandas
            - Scikit-learn
            - Random Forest
            - Gradio
            """
        )

    gr.Markdown(
        """
        ---

        **Research Demo | Sylheti Speech Emotion Classification**
        """
    )


# ============================================================
# 8. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )
