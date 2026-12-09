# Sylheti Paralanguage-Aware Virtual Assistant

### Bridging the Emotion Gap in a Low-Resource Language

A research project exploring speech-based emotion recognition for **Sylheti**, a low-resource language. This project investigates the acoustic characteristics of Sylheti speech and evaluates machine learning approaches for recognizing emotional states from voice recordings, with particular emphasis on generalization to previously unseen speakers.

> **Current Stage:** Dataset preparation, audio preprocessing, acoustic feature extraction, validation, exploratory visualization, four evaluation experiments, and final result analysis have been completed. The current implementation is a preliminary seven-class speech emotion classification system and a foundation for a future emotion-aware Sylheti virtual assistant.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Overview](#2-dataset-overview)
3. [Project Workflow](#3-project-workflow)
4. [Data Processing Pipeline](#4-data-processing-pipeline)
5. [Experimental Setup](#5-experimental-setup)
6. [Experimental Results](#6-experimental-results)
7. [Result Analysis and Discussion](#7-result-analysis-and-discussion)
8. [Project Structure](#8-project-structure)
9. [Fixed Sylheti Sentences](#9-fixed-sylheti-sentences)
10. [Technologies Used](#10-technologies-used)
11. [Reproducibility](#11-reproducibility)
12. [Current Progress and Future Work](#12-current-progress-and-future-work)
13. [Overall Summary](#13-overall-summary)

---

## 1. Project Overview

Human speech communicates more than linguistic content. Vocal characteristics such as pitch, energy, speaking style, and spectral patterns can convey emotional information, making paralanguage an important component of human communication.

However, speech emotion recognition for low-resource languages such as Sylheti remains challenging because of limited datasets, speaker variability, and a lack of established language-specific resources.

This project aims to establish a Sylheti speech emotion recognition pipeline using acoustic features and machine learning techniques.

The current implementation focuses on **seven-class emotion classification from acoustic features**. A longer-term objective is to integrate emotion-aware speech processing into a Sylheti virtual assistant.

### Current Objectives

- Build and organize a structured Sylheti speech emotion dataset.
- Standardize and validate audio recordings.
- Analyze silence and segment speech regions.
- Extract meaningful acoustic features.
- Explore emotion-related acoustic patterns through visualization.
- Evaluate machine learning models using sample-level and speaker-independent protocols.
- Investigate the effect of nested hyperparameter tuning.
- Establish reproducible baseline results for future research.

---

## 2. Dataset Overview

The current dataset contains **1,260 Sylheti audio recordings** collected from six speakers.

The dataset is balanced across seven emotion categories and six speakers.

### 2.1 Dataset Statistics

| Category | Details |
|---|---:|
| Total recordings | **1,260** |
| Number of speakers | 6 |
| Female speakers | 3 |
| Male speakers | 3 |
| Emotion classes | 7 |
| Recordings per speaker | 210 |
| Recordings per emotion | 180 |
| Recordings per speaker-emotion combination | 30 |
| Unique sentences per speaker-emotion | 10 |
| Takes per sentence | 3 |

### 2.2 Speakers

| Speaker ID | Gender | Recordings |
|---|---|---:|
| Fariba | Female | 210 |
| Wasima | Female | 210 |
| Chaity | Female | 210 |
| Arfat | Male | 210 |
| Joy | Male | 210 |
| Sadikul | Male | 210 |
| **Total** | **3 Female + 3 Male** | **1,260** |

**Speaker age range:** 20–30 years.

### 2.3 Emotion Classes

The dataset contains seven emotion categories:

1. Anger
2. Disgust
3. Fear
4. Happiness
5. Neutral
6. Sadness
7. Surprise

Each emotion contains exactly **180 recordings**.

### 2.4 Recording Structure

Each speaker recorded:

- 7 emotion categories
- 10 unique sentences per emotion
- 3 takes per sentence

Therefore:

```text
7 emotions × 10 sentences × 3 takes = 210 recordings per speaker

6 speakers × 210 recordings = 1,260 recordings
```

Each speaker-emotion combination contains 30 recordings, maintaining an equal distribution across all classes.

### 2.5 Filename Convention

Recordings follow a structured naming convention:

```text
gender_sentenceID_speakerID_emotion_take.extension
```

Examples:

```text
f_1_chaity_anger_1
m_1_sadikul_anger_1
```

| Component | Meaning |
|---|---|
| f / m | Female / Male |
| Sentence ID | Sentence identifier (1–10) |
| Speaker ID | Speaker name |
| Emotion | Emotion label |
| Take | Recording take number |

The dataset uses ten sentence IDs for each speaker-emotion combination, with three recordings per sentence.

This structure supports consistent organization and controlled evaluation.

### 2.6 Emotion Distribution

![Emotion distribution across the dataset](dataset/features/plots/emotion_distribution.png)

*Figure 1. Distribution of the seven emotion classes across the 1,260 recordings.*

---

## 3. Project Workflow

The complete processing and evaluation pipeline follows this sequence:

```text
                 Raw Audio Dataset
                  (1,260 recordings)
                          |
                          v
                 Filename Validation
                          |
                          v
                  Metadata Creation
                          |
                          v
                    Audio Conversion
                          |
                          v
                    WAV Verification
                          |
                          v
             Duration & Silence Analysis
                          |
                          v
                  Speech Segmentation
                          |
                          v
               Speech Dataset Merging
                          |
                          v
              Acoustic Feature Extraction
                          |
                          v
                   Feature Validation
                          |
                          v
              Dataset Balance Validation
                          |
                          v
                 Dataset Visualization
                          |
                          v
              Stratified 80:20 Evaluation
                          |
                          v
          Stratified 5-Fold Cross-Validation
                          |
                          v
                LOSO Baseline Evaluation
                          |
                          v
           LOSO Nested Hyperparameter Tuning
                          |
                          v
           Final Comparison & Visualization
                          |
                          v
                   Result Analysis
```

---

## 4. Data Processing Pipeline

### Step 1: Filename Validation and Metadata Creation

**Script:** `src/build_metadata.py`

The metadata generation process:

- Validated recording filenames and naming conventions.
- Checked speaker IDs and gender information.
- Verified emotion labels, sentence IDs, and take numbers.
- Checked duplicate filenames and inconsistent metadata.
- Validated the expected number of recordings for each speaker and emotion.

**Output:** `dataset/metadata.csv`

**Result:**

- 1,260 valid metadata rows.
- 210 recordings per speaker.
- 180 recordings per emotion.
- 30 recordings per speaker-emotion combination.
- Zero validation errors.

### Step 2: Audio Conversion

**Script:** `src/convert_audio.py`

Original recordings were available in different audio formats.

The conversion process standardized recordings into:

- WAV format
- Mono channel
- 16 kHz sample rate
- 16-bit PCM encoding

**Output:** `dataset/processed/`

**Result:**

- 420 recordings successfully converted.
- 840 recordings already in the required format and skipped.
- Zero conversion failures.

### Step 3: Audio Verification

**Script:** `src/verify_audio.py`

The converted and existing recordings were verified to ensure:

- Correct WAV format.
- Correct sample rate.
- Mono audio channel.
- 16-bit PCM encoding.
- No missing or unexpected WAV files.

**Result:** All 1,260 recordings were verified successfully, with zero failures.

### Step 4: Duration and Silence Analysis

**Scripts:**

- `src/analyze_duration_silence.py`
- `src/analyze_silence_types.py`

Audio duration and different types of silence were analyzed:

- Leading silence
- Internal silence
- Trailing silence

This analysis helped characterize the recordings and informed the speech segmentation process.

### Step 5: Speech Segmentation

**Scripts:**

- `src/segment_speech_energy.py`
- `src/segment_new_speakers.py`

An energy-based segmentation approach was used to identify speech regions and reduce unnecessary silence.

The segmentation process uses short-time RMS energy, a noise-floor-based threshold, smoothing, and padding to reduce the risk of cutting speech at the beginning or end.

The original four-speaker recordings and the two newly added speakers were processed separately before merging.

**Outputs:**

- `dataset/speech_only/`
- `dataset/speech_only_new/`
- `dataset/speech_only_all/`

**Result:**

- Original recordings segmented: 840/840.
- New speaker recordings segmented: 420/420.
- Combined speech recordings: 1,260.
- No segmentation failures.

The original source folders were preserved after merging.

### Step 6: Acoustic Feature Extraction

**Script:** `src/extract_acoustic_features.py`

A total of **34 numerical acoustic features** were extracted from each segmented speech recording.

| Feature Group | Number of Features |
|---|---:|
| MFCC Mean and Standard Deviation | 26 |
| Pitch Mean and Standard Deviation | 2 |
| RMS Energy Mean and Standard Deviation | 2 |
| Zero Crossing Rate Mean and Standard Deviation | 2 |
| Spectral Centroid Mean and Standard Deviation | 2 |
| **Total** | **34** |

Feature extraction was performed using Librosa.

Important extraction settings include:

- Sampling rate: 16,000 Hz
- MFCC: 13 coefficients
- MFCC FFT size: 1,024
- MFCC hop length: 256
- Pitch estimation: YIN
- Pitch range: 65–400 Hz

For MFCC, pitch, RMS, zero crossing rate, and spectral centroid, mean and standard deviation statistics were calculated.

**Output:**

`dataset/features/speech_only_all_acoustic_features.csv`

**Result:**

- 1,260 recordings processed.
- 34 acoustic features extracted per recording.
- 1,260 rows and 40 columns.
- Six metadata columns and 34 numerical feature columns.
- Zero extraction failures.
- Zero pitch warnings.

### Step 7: Feature Validation

**Script:** `src/validate_features.py`

The extracted feature dataset was validated for:

- Missing values.
- Infinite values.
- Duplicate rows and filenames.
- Constant features.
- Unexpected emotion labels and speakers.
- Numerical feature consistency.
- Expected dataset dimensions and class distributions.

**Result:** All feature validation checks passed.

### Step 8: Dataset Balance Validation

**Script:** `src/validate_dataset_balance.py`

The dataset distribution was checked across:

- Speakers
- Emotions
- Gender
- Sentence IDs
- Takes
- Duplicate and unexpected recordings

**Result: 8/8 validation checks passed.**

The final dataset contains:

- 210 recordings per speaker.
- 180 recordings per emotion.
- 30 recordings per speaker-emotion combination.
- 10 unique sentences per speaker-emotion combination.
- 3 takes per sentence.
- 3 male and 3 female speakers.

### Step 9: Dataset Visualization

**Script:** `src/visualize_dataset.py`

Several visualizations were generated to explore the distribution and acoustic characteristics of the dataset.

#### Emotion Distribution

![Emotion distribution](dataset/features/plots/emotion_distribution.png)

#### Acoustic Feature Distribution

![Acoustic feature boxplots](dataset/features/plots/acoustic_feature_boxplots.png)

#### MFCC Emotion Heatmap

![MFCC emotion heatmap](dataset/features/plots/mfcc_emotion_heatmap.png)

#### Emotion Feature Profile

![Emotion feature profile heatmap](dataset/features/plots/emotion_feature_profile_heatmap.png)

#### PCA Visualization

![PCA emotion visualization](dataset/features/plots/pca_emotion_visualization.png)

The first two principal components explain approximately **43.74%** of the total feature variance:

- PC1: 29.85%
- PC2: 13.89%

#### Acoustic Feature Comparison

![Emotion acoustic feature comparison](dataset/features/plots/emotion_acoustic_feature_comparison.png)

These visualizations provide an initial understanding of acoustic patterns and potential overlap between emotion categories.

---

## 5. Experimental Setup

After completing dataset preparation and validation, four evaluation experiments were conducted.

The experiments were organized into two evaluation categories:

1. **Sample-level evaluation:** Stratified 80:20 hold-out and Stratified 5-Fold Cross-Validation.
2. **Speaker-independent evaluation:** Leave-One-Speaker-Out (LOSO) baseline and LOSO nested hyperparameter tuning.

This distinction is important because sample-level splits may contain recordings from the same speakers in both training and testing sets, whereas LOSO evaluates on a speaker excluded entirely from training.

### 5.1 Model Input

Only the 34 numerical acoustic features were used as model inputs.

The following metadata columns were excluded from model input:

- Filename
- Emotion
- Speaker ID
- Gender
- Sentence ID
- Take number

The emotion column was used as the target label.

### 5.2 Models Evaluated

**1. Support Vector Machine (SVM)**

- RBF kernel
- C = 1
- Gamma = scale
- StandardScaler
- Balanced class weights

**2. Random Forest**

- 300 estimators
- Random state = 42
- Balanced class weights

**3. Dummy Baselines**

- Dummy Uniform
- Dummy Most Frequent

Dummy classifiers were included to provide reference performance.

### 5.3 Evaluation Metrics

The following metrics were used:

- Accuracy
- Macro-F1 (primary metric)
- Weighted-F1
- Precision
- Recall
- Confusion Matrix

Macro-F1 was emphasized because it calculates performance across all seven emotion classes without allowing larger classes to dominate the evaluation.

### 5.4 Stratified 80:20 Hold-out Evaluation

**Script:** `src/train_stratified_baseline.py`

A stratified train-test split was performed using:

- Training proportion: 80%
- Testing proportion: 20%
- Random state: 42
- Stratification: Emotion labels

| Dataset | Recordings |
|---|---:|
| Training | 1,008 |
| Testing | 252 |
| **Total** | **1,260** |

Each emotion contributed 144 training and 36 testing recordings.

All six speakers are represented in both subsets. Therefore, this experiment measures sample-level performance and is not a speaker-independent evaluation.

### 5.5 Stratified 5-Fold Cross-Validation

**Script:** `src/train_stratified_cv.py`

Stratified 5-Fold Cross-Validation was conducted using:

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Stratification: Emotion labels

Each fold uses approximately 80% of the recordings for training and 20% for testing.

The four models were evaluated across all five folds, producing 20 model-fold evaluations.

This experiment provides a more stable sample-level performance estimate, but speakers still overlap between training and testing partitions.

### 5.6 Leave-One-Speaker-Out (LOSO) Baseline Evaluation

**Script:** `src/train_loso_baseline.py`

A six-fold Leave-One-Speaker-Out evaluation strategy was used.

In each fold:

- Five speakers were used for training.
- One completely unseen speaker was used for testing.
- Training set: 1,050 recordings.
- Testing set: 210 recordings.

| Fold | Held-out Speaker | Gender | Training Recordings | Testing Recordings |
|---|---|---|---:|---:|
| 1 | Arfat | Male | 1,050 | 210 |
| 2 | Chaity | Female | 1,050 | 210 |
| 3 | Fariba | Female | 1,050 | 210 |
| 4 | Joy | Male | 1,050 | 210 |
| 5 | Sadikul | Male | 1,050 | 210 |
| 6 | Wasima | Female | 1,050 | 210 |

The held-out speaker was completely excluded from the corresponding training fold.

This evaluation provides a more realistic estimate of generalization to previously unseen speakers within the current dataset.

### 5.7 LOSO Nested Hyperparameter Tuning

**Script:** `src/tune_loso_nested.py`

A separate nested LOSO experiment was conducted to investigate whether hyperparameter optimization could improve speaker-independent performance.

The evaluation used:

- Outer validation: Leave-One-Group-Out (six speaker folds).
- Inner validation: GroupKFold with five folds.
- Group variable: Speaker ID.
- Hyperparameter selection metric: Macro-F1.

The outer test speaker remained excluded from both inner training and hyperparameter selection.

**SVM search space:**

- RBF kernel with C values: 0.1, 1, 10, 100.
- RBF gamma: scale, auto, 0.01, 0.1.
- Linear kernel with C values: 0.1, 1, 10, 100.

**Random Forest search space:**

- Number of estimators: 300.
- Maximum depth: None or 20.
- Minimum samples split: 2 or 5.
- Minimum samples leaf: 1 or 2.
- Maximum features: sqrt or 0.5.

Both baseline and tuned models were evaluated on the same outer LOSO folds, allowing a direct comparison of tuning effects.

---

## 6. Experimental Results

### 6.1 Stratified 80:20 Hold-out Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Random Forest | **0.6508** | **0.6460** |
| SVM | 0.5794 | 0.5780 |
| Dummy Uniform | 0.1389 | 0.1370 |
| Dummy Most Frequent | 0.1429 | 0.0357 |

Random Forest achieved the highest accuracy and Macro-F1 in this sample-level experiment.

![Stratified 80:20 comparison](dataset/features/model_results/Final_Comparison_1260/01_stratified_80_20_comparison.png)

*Figure 2. Accuracy and Macro-F1 comparison for the stratified 80:20 hold-out experiment.*

### 6.2 Stratified 5-Fold Cross-Validation Results

Results are reported as mean ± standard deviation across five folds.

| Model | Accuracy (Mean ± SD) | Macro-F1 (Mean ± SD) |
|---|---:|---:|
| Random Forest | **0.6452 ± 0.0258** | **0.6441 ± 0.0265** |
| SVM | 0.5381 ± 0.0373 | 0.5351 ± 0.0381 |
| Dummy Uniform | 0.1317 ± 0.0165 | 0.1305 ± 0.0164 |
| Dummy Most Frequent | 0.1429 ± 0.0000 | 0.0357 ± 0.0000 |

Random Forest again achieved the highest sample-level performance.

![Stratified 5-fold accuracy](dataset/features/model_results/Final_Comparison_1260/02_stratified_5fold_accuracy.png)

*Figure 3. Accuracy across five stratified folds.*

![Stratified 5-fold Macro-F1](dataset/features/model_results/Final_Comparison_1260/03_stratified_5fold_macro_f1.png)

*Figure 4. Macro-F1 across five stratified folds.*

### 6.3 LOSO Baseline Results

Results are reported as mean ± standard deviation across six held-out speakers.

| Model | Accuracy (Mean ± SD) | Macro-F1 (Mean ± SD) |
|---|---:|---:|
| SVM | **0.1984 ± 0.0566** | **0.1465 ± 0.0422** |
| Random Forest | 0.1722 ± 0.0457 | 0.1217 ± 0.0490 |
| Dummy Uniform | 0.1333 ± 0.0000 | 0.1326 ± 0.0000 |
| Dummy Most Frequent | 0.1429 ± 0.0000 | 0.0357 ± 0.0000 |

Unlike the sample-level experiments, SVM achieved the best performance among the trained models in the speaker-independent LOSO baseline evaluation.

![LOSO baseline accuracy](dataset/features/model_results/Final_Comparison_1260/04_loso_baseline_accuracy.png)

*Figure 5. Mean accuracy across six held-out speakers.*

![LOSO baseline Macro-F1](dataset/features/model_results/Final_Comparison_1260/05_loso_baseline_macro_f1.png)

*Figure 6. Mean Macro-F1 across six held-out speakers.*

### 6.4 LOSO Nested Hyperparameter Tuning Results

The nested LOSO experiment compared baseline and tuned versions of SVM and Random Forest on the same outer folds.

| Model | Accuracy (Mean ± SD) | Macro-F1 (Mean ± SD) |
|---|---:|---:|
| SVM Baseline | 0.1984 ± 0.0566 | 0.1465 ± 0.0422 |
| **SVM Tuned** | **0.2294 ± 0.0743** | **0.1703 ± 0.0668** |
| Random Forest Baseline | 0.1722 ± 0.0457 | 0.1217 ± 0.0490 |
| Random Forest Tuned | 0.1754 ± 0.0467 | 0.1232 ± 0.0471 |

The tuned SVM achieved the best speaker-independent result among the evaluated models.

The SVM tuning improvement was:

- Accuracy: 19.84% → 22.94%.
- Absolute accuracy improvement: approximately 3.10 percentage points.
- Macro-F1: 0.1465 → 0.1703.
- Absolute Macro-F1 improvement: approximately 0.0238.

Random Forest showed only a small improvement after tuning.

![Nested LOSO baseline versus tuned](dataset/features/model_results/Final_Comparison_1260/06_nested_loso_baseline_vs_tuned.png)

*Figure 7. Baseline and tuned model performance in nested LOSO evaluation. Error bars represent standard deviation across outer folds.*

### 6.5 Speaker-wise LOSO Performance

The nested LOSO experiment was also analyzed at the held-out speaker level.

![Speaker-wise LOSO Macro-F1](dataset/features/model_results/Final_Comparison_1260/07_speaker_wise_loso_macro_f1.png)

*Figure 8. Speaker-wise Macro-F1 comparison for baseline and tuned models.*

For SVM, tuning improved Macro-F1 for five of the six held-out speakers. Performance declined for Wasima.

This indicates that hyperparameter tuning did not produce uniform improvements across all speakers.

### 6.6 Emotion-wise F1 Analysis

Emotion-wise F1 scores were calculated by averaging the per-fold class-wise F1 scores across the six LOSO folds.

The following comparison shows the effect of SVM hyperparameter tuning.

| Emotion | SVM Baseline F1 | SVM Tuned F1 |
|---|---:|---:|
| Anger | 0.2359 | 0.2515 |
| Disgust | 0.1094 | 0.0784 |
| Fear | 0.2180 | 0.2841 |
| Happiness | 0.0864 | 0.1498 |
| Neutral | 0.1140 | 0.1617 |
| Sadness | 0.1349 | 0.1405 |
| Surprise | 0.1271 | 0.1263 |

![Emotion-wise nested LOSO F1](dataset/features/model_results/Final_Comparison_1260/08_emotion_wise_nested_loso_f1.png)

*Figure 9. Mean emotion-wise F1 comparison between baseline and tuned SVM in nested LOSO evaluation.*

Tuning improved the F1 scores for anger, fear, happiness, neutral, and sadness. Disgust and surprise did not improve.

Fear showed the largest absolute improvement, while disgust showed a decline.

---

## 7. Result Analysis and Discussion

### 7.1 Sample-level vs Speaker-independent Performance

Random Forest achieved strong sample-level performance:

- 65.08% accuracy in the 80:20 hold-out experiment.
- 64.52% mean accuracy in five-fold cross-validation.

However, its mean LOSO accuracy was 17.22%.

SVM also showed a reduction in performance when moving from sample-level evaluation to speaker-independent evaluation.

This performance gap suggests that the models may learn acoustic patterns that are partly dependent on the speakers represented in the training data.

Since sample-level splits contain recordings from the same speakers in both training and testing sets, they do not provide the same evidence of generalization to unseen speakers as LOSO.

**The sample-level and LOSO scores should therefore be interpreted separately rather than treated as directly comparable estimates under the same evaluation protocol.**

### 7.2 Model Comparison under LOSO

SVM performed better than Random Forest in the six-speaker LOSO baseline experiment.

SVM achieved a mean Macro-F1 of 0.1465, compared with 0.1217 for Random Forest.

The SVM Macro-F1 was also above the Dummy Uniform baseline of 0.1326, whereas Random Forest's Macro-F1 was below that reference value.

This suggests that SVM provided the stronger balanced-class baseline under the current feature representation and evaluation setting.

However, the results remain preliminary and do not establish that SVM will always outperform Random Forest on larger or more diverse Sylheti datasets.

### 7.3 Effect of Hyperparameter Tuning

Nested LOSO tuning improved SVM performance:

- Accuracy increased by approximately 3.10 percentage points.
- Macro-F1 increased by approximately 0.0238.

The improvement across five of six held-out speakers is encouraging, but the decline for Wasima indicates remaining speaker-specific challenges.

Random Forest showed only marginal improvement, suggesting that hyperparameter optimization alone may not be sufficient to address its generalization limitations.

### 7.4 Emotion Recognition Challenges

The emotion-wise results show that classification performance varies substantially across emotion categories.

Fear achieved the highest tuned SVM F1 score (0.2841), while disgust had the lowest (0.0784).

The decline in disgust performance after tuning suggests that the optimized model may have changed its decision boundaries in ways that benefited some emotions but negatively affected others.

The pooled tuned SVM confusion matrix also showed several recurring misclassification patterns:

- Surprise predicted as anger: 47 recordings.
- Disgust predicted as anger: 42 recordings.
- Happiness predicted as neutral: 39 recordings.
- Sadness predicted as neutral: 34 recordings.

These patterns suggest that some emotion categories may share acoustic characteristics that are difficult to distinguish using the current feature representation.

### 7.5 Overall Interpretation

The results highlight an important distinction between recognizing emotions in recordings from represented speakers and recognizing emotions in recordings from previously unseen speakers.

The sample-level experiments demonstrate that the extracted acoustic features contain useful emotion-related information under speaker-overlapping evaluation.

However, the LOSO results reveal that generalization to unseen speakers remains challenging.

Nested tuning provides a measurable improvement for SVM, but the overall performance indicates that further improvements in feature representation, dataset diversity, and modeling approaches are necessary.

These findings are treated as preliminary research evidence rather than a demonstration of a production-ready emotion recognition system.

---

## 8. Project Structure

The main project structure is organized as follows:

```text
Sylheti_Paralanguage_VA/
│
├── dataset/
│   ├── raw/
│   ├── processed/
│   ├── speech_only/
│   ├── speech_only_new/
│   ├── speech_only_all/
│   ├── metadata.csv
│   │
│   └── features/
│       ├── plots/
│       ├── speech_only_all_acoustic_features.csv
│       ├── feature_extraction_all_report.csv
│       │
│       └── model_results/
│           ├── Stratified_80_20_1260/
│           ├── Stratified_5Fold_CV_1260/
│           ├── LOSO_6_speakers_1260/
│           │   └── visualizations/
│           ├── LOSO_Nested_Tuning_1260/
│           └── Final_Comparison_1260/
│
├── src/
│   ├── build_metadata.py
│   ├── convert_audio.py
│   ├── verify_audio.py
│   ├── analyze_duration_silence.py
│   ├── analyze_silence_types.py
│   ├── extract_acoustic_features.py
│   ├── validate_features.py
│   ├── validate_dataset_balance.py
│   ├── visualize_dataset.py
│   ├── segment_speech_energy.py
│   ├── segment_new_speakers.py
│   ├── train_stratified_baseline.py
│   ├── train_stratified_cv.py
│   ├── train_loso_baseline.py
│   ├── tune_loso_nested.py
│   ├── visualize_loso_6_speakers.py
│   └── visualize_final_comparison.py
│
└── README.md
```

*Note: The structure above highlights the main project files and result directories. Additional diagnostic scripts and generated files may also be present.*

---

## 9. Fixed Sylheti Sentences

The same ten fixed Sylheti sentences were used across the recording structure to maintain sentence consistency.

1. হে আখতা ফি রি য়া আইল্ল ো।
2. আশমান ো জত ো ফাকি উড়ে র।
3. তুমি ত ো আমারে কি চ্ছুখইলায়না।
4. রাস্তাত জত ো মানষু জমা অইছইন।
5. তাই আস্তা রাইত হজাগ আছি ল।
6. বাইচ্চাটা এখলা ঘর ো বইতাখছে ।
7. গাছর ডাল ভাংগি য়া ফড়ি গে ছ।
8. তারা আইজ রাইত জাইবা গি ।
9. হে দরজা বন্ধ খরি লছে ।
10. কুনতা বজু তাম ফারলাম না।

---

## 10. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Audio Processing | FFmpeg, Librosa |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib |
| Development | Visual Studio Code |
| Version Control | Git, GitHub |

---

## 11. Reproducibility

The project uses Python scripts for dataset processing, feature extraction, model training, evaluation, and visualization.

### Main Input Files

- `dataset/metadata.csv`
- `dataset/features/speech_only_all_acoustic_features.csv`

### Main Experiment Scripts

| Experiment | Script |
|---|---|
| Stratified 80:20 | `src/train_stratified_baseline.py` |
| Stratified 5-Fold CV | `src/train_stratified_cv.py` |
| LOSO Baseline | `src/train_loso_baseline.py` |
| LOSO Nested Tuning | `src/tune_loso_nested.py` |

### Visualization Scripts

| Purpose | Script |
|---|---|
| Dataset visualization | `src/visualize_dataset.py` |
| LOSO result visualization | `src/visualize_loso_6_speakers.py` |
| Final comparison visualization | `src/visualize_final_comparison.py` |

### Running the Experiments

From the project root directory, run the corresponding script:

**Stratified 80:20:**

```bash
python src/train_stratified_baseline.py
```

**Stratified 5-Fold Cross-Validation:**

```bash
python src/train_stratified_cv.py
```

**LOSO Baseline:**

```bash
python src/train_loso_baseline.py
```

**LOSO Nested Hyperparameter Tuning:**

```bash
python src/tune_loso_nested.py
```

**Generate Final Comparison Figures:**

```bash
python src/visualize_final_comparison.py
```

The experiment scripts use the prepared feature dataset and save their results in their respective experiment directories under:

```text
dataset/features/model_results/
```

**Important:** Dataset preparation and feature extraction must be completed before running the model training scripts. The original dataset and intermediate processing outputs should be preserved.

---

## 12. Current Progress and Future Work

### Completed

- [x] Collection and organization of 1,260 Sylheti recordings.
- [x] Six-speaker dataset preparation.
- [x] Seven-class emotion organization.
- [x] Filename validation and metadata generation.
- [x] Audio conversion and standardization.
- [x] WAV verification.
- [x] Duration and silence analysis.
- [x] Energy-based speech segmentation.
- [x] Merging all segmented recordings.
- [x] Extraction of 34 acoustic features.
- [x] Feature validation.
- [x] Dataset balance validation.
- [x] Dataset visualization.
- [x] Stratified 80:20 hold-out evaluation.
- [x] Stratified 5-Fold Cross-Validation.
- [x] Six-speaker LOSO baseline evaluation.
- [x] SVM and Random Forest baseline comparison.
- [x] Dummy baseline comparison.
- [x] LOSO nested hyperparameter tuning.
- [x] Speaker-wise and emotion-wise analysis.
- [x] Confusion matrix analysis.
- [x] Final comparison and visualization.
- [x] Result summary generation.

### Future Work

- Investigate the reasons behind emotion-wise classification errors.
- Explore improved acoustic and prosodic feature representations.
- Investigate speaker normalization and speaker variability.
- Explore additional machine learning and deep learning approaches.
- Expand the dataset with more speakers and recordings.
- Improve generalization to unseen speakers.
- Investigate more robust evaluation across diverse recording conditions.
- Explore self-supervised speech representations for low-resource speech emotion recognition.
- Develop an emotion-aware Sylheti virtual assistant that can use recognized emotional information to support appropriate responses.

---

## 13. Overall Summary

This project has established a structured preliminary research pipeline for Sylheti speech emotion recognition using **1,260 recordings from six speakers across seven emotion categories**.

All recordings were standardized, verified, segmented, and transformed into 34 numerical acoustic features. The resulting feature dataset contains 1,260 rows and 40 columns, including metadata, and passed the implemented feature integrity and dataset balance validation checks.

Four evaluation experiments were conducted:

1. Stratified 80:20 hold-out evaluation.
2. Stratified 5-Fold Cross-Validation.
3. Six-speaker Leave-One-Speaker-Out baseline evaluation.
4. LOSO nested hyperparameter tuning.

Random Forest achieved the strongest sample-level results, while SVM performed better in the speaker-independent baseline evaluation. Nested tuning further improved SVM performance, although generalization remained challenging and improvements were not uniform across speakers and emotion categories.

The findings demonstrate that speaker-independent Sylheti speech emotion recognition remains a challenging research problem. The current work provides a reproducible foundation for investigating acoustic emotion patterns and improving generalization in a low-resource language.

The long-term vision is to extend this research into a **paralanguage-aware Sylheti virtual assistant** capable of incorporating emotional information from speech into more contextually appropriate interactions.

---

**Project Status:** Preliminary dataset processing, acoustic feature extraction, validation, four evaluation experiments, and final result analysis completed. Further research and virtual assistant development remain future objectives.
