# Fine-Grained Emotion Classification in Mobile App Reviews

Reproduction of *What About Emotions? Guiding Fine-Grained Emotion Extraction from Mobile App Reviews*, with supervised emotion classifiers, rare-label experiments, TensorBoard monitoring, and a TensorFlow neural-network extension.

**Contributors:** Shraddha Debata, Sreya, and Jaspreet.

**Results snapshot:** [`fb7c5e5`](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/commit/fb7c5e529be52a4de20beac86dc78c0de0946daf), December 1, 2026. Documentation updated December 11, 2026. All metrics below come from saved outputs in this repository, including the TensorFlow results added by that commit.

## Results at a Glance

The regularized Linear SVM has the highest recorded eight-emotion test **macro-F1, 0.3650**. Class weighting improves macro-F1, threshold tuning improves validation but reduces test F1, and the first TensorFlow network underfits. No single approach is best on every metric.

| Approach | Micro precision | Micro recall | Micro-F1 | Macro-F1 | Rare macro-F1 | Hamming loss ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Prevalence baseline | 0.2362 | 0.8508 | 0.3697 | 0.1865 | 0.0000 | 0.4026 |
| Logistic Regression | 0.8226 | 0.2818 | 0.4198 | 0.1907 | 0.0000 | 0.1081 |
| Unweighted Linear SVM | 0.7250 | 0.4807 | 0.5781 | 0.3287 | 0.0417 | 0.0974 |
| Balanced SVM | 0.6741 | 0.5028 | 0.5759 | 0.3434 | 0.0742 |  |
| Balanced SVM + tuned thresholds | 0.5604 | 0.5635 | 0.5620 | 0.3277 | 0.0662 | 0.1219 |
| Grouped-CV regularized SVM | 0.5810 | 0.5746 | 0.5778 | 0.3650 | 0.1056 | 0.1166 |
| TensorFlow neural network | 0.2270 | 0.6133 | 0.3313 | 0.1295 | 0.0120 | 0.3436 |

These supervised results use the same **163 test records** and eight emotion labels. They cannot be directly compared with full-dataset ten-label LLM reproduction scores.

- [Complete results summary, interpretations, and all 92 charts](RESULTS_SUMMARY.md)
- [Machine-readable supervised metrics](docs/results/supervised_metrics.csv)
- [Chart inventory and source hashes](docs/results/chart_manifest.json)
- [Analysis provenance](docs/results/provenance.json)

## Project Scope

The project has two evaluation tracks:

1. **Paper reproduction:** dataset checks, human/LLM agreement, published tables and figures, and historical time/cost analysis using the released annotations.
2. **Supervised extensions:** TF-IDF classifiers for eight emotions, class weighting, validation-specific thresholds, grouped-CV regularization, interactive inference, and a neural network with true epoch curves.

The neural network is an extension, not an implementation claimed to be part of the original paper.

| Component | Current status |
| --- | --- |
| Experiment 1 — Dataset statistics | Implemented; saved results present |
| Experiment 2 — Human/LLM evaluation | Implemented; Tables 1–6 and proposal Figures 3–4 present |
| Experiment 3 — Baseline, LR, and SVM | Implemented; 12-setting validation search and held-out metrics |
| Experiment 4 — Rare emotions and class weights | Implemented; controlled balanced/unweighted comparison |
| Experiment 5 — Emotion-specific thresholds | Implemented; negative overall test-F1 result retained |
| Experiment 6 — User-entered reviews | Implemented; current display-label issue noted below |
| Grouped-CV SVM and TensorBoard | Implemented; regularization comparisons and learning curves |
| TensorFlow neural network | Implemented; 63 recorded epochs, restored epoch 53, loss/F1 curves |

## Dataset and Labels

The released dataset contains **1,112 sentence records**, ten app categories, and **257 normalized application names** (259 raw names). It has **1,274 positive annotation labels**, versus 1,272 printed in the paper: Trust is 152 rather than 151, and Disgust is 50 rather than 49. The released labels are preserved.

| Label | Released count | Label | Released count |
| --- | ---: | --- | ---: |
| Joy | 372 | Sadness | 303 |
| Trust | 152 | Disgust | 50 |
| Fear | 24 | Anger | 27 |
| Surprise | 54 | Anticipation | 182 |
| Neutral | 88 | Reject | 22 |

The supervised targets are:

```text
Joy, Trust, Fear, Surprise, Sadness, Disgust, Anger, Anticipation
```

All 22 Reject-marked records are excluded from supervised experiments while preserving split membership. Eighty-six Neutral-only examples remain as eight-zero targets; mixed Neutral/emotion records retain their emotions. Neutral and Reject are not separate supervised outputs. No predicted emotion is not confirmed Neutral.

## Evaluation Protocol

| Partition | Original records | Eligible supervised records |
| --- | ---: | ---: |
| Training | 775 | 761 |
| Validation | 169 | 166 |
| Test | 168 | 163 |

Shared review IDs and normalized identical sentences are kept in connected groups. The code checks exact group separation and screens long texts for conservative lexical near duplicates. The split does not hold out entire applications.

TF-IDF and classifiers fit on their fitting partition only. Validation selects the original settings, class weighting, thresholds, and the neural stopping epoch. The regularization extension selects settings through three grouped folds inside the original training partition, with TF-IDF fitted separately per fold.

Report precision, recall, standard micro-/macro-F1, per-emotion F1, rare-emotion macro-F1, and Hamming loss where available. Rare macro-F1 averages Fear, Anger, Disgust, and Surprise. Higher F1 is better; lower Hamming loss is better.

Earlier ten-label random-80/20 exploratory scores remain in the notebook but are not the grouped eight-label benchmark.

## Main Findings

### Paper Reproduction

Saved outputs recover final mean human-pair Cohen's kappa of **0.694** and combined LLM paper-compatible precision, recall, and F1 of **70.68%, 66.80%, and 68.68%**. Published aggregate targets are 70.68%, 66.81%, and 68.69%. Per-label Table IV matches at the printed precision.

The main notebook distinguishes paper-compatible aggregation from standard F1. The supporting `LLM_Baseline.ipynb` and upstream script use additional conventions: the row labeled “Weighted Average” is actually a simple mean across label rows, while “Non-weighted Average” includes flattened binary negative/positive classes. Do not combine these as one metric. [Details and charts](RESULTS_SUMMARY.md#9-supporting-llm-notebook-separate-metric-conventions).

### Class Weighting and Thresholds

Balanced class weights improve test macro-F1 from **0.3287 to 0.3434**, but micro-F1 declines slightly from 0.5781 to 0.5759. Improvements are not uniform across emotions.

Threshold tuning increases validation macro-F1 from **0.3654 to 0.4450** but decreases test macro-F1 from **0.3434 to 0.3277**. This is consistent with validation-specific overfitting. For the SVM, the 0.10–0.90 grid represents positions across validation margin ranges, not probabilities. Cutoffs are frozen; the 40% validation precision constraint is not a test guarantee. Fear has no feasible candidate in this grid and is flagged for abstention.

### Regularized SVM

The grouped-CV extension selects **balanced SVM, C=0.1, unigrams, maximum 1,000 features, min_df=2**. Mean development-fold macro-F1 is **0.3777** versus 0.2903 for the reference. It uses the standard zero decision cutoff.

| Metric | Balanced baseline | Regularized SVM |
| --- | ---: | ---: |
| Training macro-F1 | 1.0000 | 0.9070 |
| Validation macro-F1 | 0.3654 | 0.4348 |
| Test macro-F1 | 0.3434 | 0.3650 |
| Training–validation gap | 0.6346 | 0.4722 |
| Test rare macro-F1 | 0.0742 | 0.1056 |

The gap shrinks but remains substantial. Test precision and Hamming loss worsen. This is a tradeoff, not proof that overfitting is eliminated. At 25% of training groups, the learning curve averages two usable folds; later points average three.

![Regularized SVM comparison and grouped learning curve](docs/results/charts/m_14_cell_180.png)

### TensorFlow Neural Network: Latest Commit

The network has one 32-unit hidden layer, 50% dropout, L2=0.01, and eight sigmoid outputs. Training uses a balanced binary loss, Adam at 0.001, batch size 32, and a fixed 0.5 threshold. TF-IDF is fitted only on training text. Early stopping restores the minimum-validation-loss weights with patience 10.

Training ran **63 epochs** and restored **epoch 53**. The epoch callback scores training and validation with identical epoch-end weights and dropout disabled; test data is not part of the epoch curves or stopping rule.

| Partition | Micro precision | Micro recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Training | 0.2129 | 0.6007 | 0.3144 | 0.1233 |
| Validation | 0.2088 | 0.6047 | 0.3104 | 0.1211 |
| Test | 0.2270 | 0.6133 | 0.3313 | 0.1295 |

The small training–validation gap (**0.0022**) accompanies low F1 on both partitions. It is consistent with underfitting/poor classification performance, not successful generalization. Weighted loss can decrease while thresholded F1 decreases. The network provides working epoch monitoring but does not replace the stronger SVM based on these results.

![TensorFlow epoch training and validation curves](docs/results/charts/m_15_cell_190.png)

## TensorBoard

Two kinds of monitoring are present:

- **SVM monitoring:** fitted-model snapshots, fold/candidate comparisons, and a data-size learning curve. These steps are not epochs.
- **Neural monitoring:** real epoch loss, macro-F1, micro-F1, and per-emotion scores under `epoch_scores/train` and `epoch_scores/validation`.

Run score-producing or training cells before opening the dashboard. A server status of 200 proves only that the server responded. The neural display checks event files, starts an available port with `--load_fast=false`, and embeds a Colab iframe. Set smoothing to zero for recorded values. A new setup run creates a new log directory; display the same run you trained.

## Run the Notebooks

### Main Project Notebook

Open [Emotion_Classification_Project.ipynb](Emotion_Classification_Project.ipynb) in Colab. The notebook retains interactive Drive/upload cells. Supply ground truth when requested, then run the grouped split and supervised experiments in order. New monitoring and neural sections reuse `exp3_train_df`, `exp3_val_df`, and `exp3_test_df`; Experiment 4 provides `best_pipeline_after_exp4` for comparison.

**Reproduction dependency:** the main paper-reproduction cells expect an external `emotion_replication` bundle with `replication.py` and `supplementary.py`. These helpers are not tracked as standalone files in this repository. Provide the previously used helper bundle; do not assume `SourceCode/Replication Package.zip` is a verified drop-in substitute. Saved notebook results remain available for inspection.

### Supporting LLM Notebook

Run [LLM_Baseline.ipynb](LLM_Baseline.ipynb) from the repository root so its `./SourceCode/ReplicationPackage/` paths resolve. It evaluates existing annotations using the original scripts and `data/COPY/` outputs. Keep its metric conventions distinct from the main notebook. See [upstream instructions](SourceCode/README.md).

The authors' dependency file is [SourceCode/ReplicationPackage/requirements.txt](SourceCode/ReplicationPackage/requirements.txt); it is not a complete current TensorFlow environment. The saved monitoring session reports **TensorFlow 2.21.0** and **scikit-learn 1.6.1**. Conditional installer code uses TensorFlow 2.20.0 only if the package is missing. This review did not establish a fully pinned clean-runtime environment.

No new provider API calls are needed to inspect/recompute the released annotation metrics. Original annotation-generation scripts are a separate workflow.

## Enter a Review

Experiment 6 defines `classify_review` and `enter_review`; the neural section defines `classify_nn_review`. Inputs can receive several emotions. Prefer one sentence at a time, matching the evaluated dataset. These demonstrations do not measure accuracy.

**Known display issue:** the committed SVM input cell also prints a fixed example's classification under “Predicted overall emotion(s).” That final line is not the entered review's result. Use the value returned in `exp6_result` for the entered review. The results documentation does not modify notebook code.

## Repository Structure

```text
.
├── Emotion_Classification_Project.ipynb
├── LLM_Baseline.ipynb
├── README.md
├── RESULTS_SUMMARY.md
├── docs/results/
│   ├── charts/                    # 28 original notebook image outputs
│   ├── chart_manifest.json        # All 92 chart occurrences and byte hashes
│   ├── supervised_metrics.csv
│   ├── source_tables.json
│   └── provenance.json
├── SourceCode/
│   ├── README.md
│   ├── LICENSE.md
│   ├── Ground Truth.csv
│   ├── Ground Truth.xlsx
│   ├── Replication Package.zip
│   └── ReplicationPackage/        # Authors' code, data, and 64 chart files
└── annotation_processing.log
```

Runtime-generated `experiment_3_results/`, `experiment_4_results/`, `experiment_5_results/`, `monitoring_results/`, and `tensorflow_nn_results/` directories are referenced by the notebook but are not all committed artifacts. The report's exported figures preserve the saved visual results without claiming to recover those model/log files.

## Evidence and Limitations

This documentation reviewed **197 main-notebook cells**, **11 supporting-notebook cells**, and their saved outputs at the pinned commit. Neither notebook contains a saved Python error output. The review did not rerun Colab uploads, training, original scripts, or interactive input, and does not certify a clean “Run all.”

All 92 image occurrences are preserved byte-for-byte, including repeated charts and supporting archived figures. Image hashes and source locations are recorded in the manifest; all existing source charts and notebook outputs remain intact.

Rare-label test supports are very small (Fear 2, Anger 4, Surprise 10, Disgust 11). These are single-split results without significance/uncertainty analysis. The test set has already been inspected, and the grouping does not establish unseen-app generalization. A final same-test, eight-label comparison with released LLM predictions remains a separate analysis rather than a conclusion from the full-dataset paper scores.

## References and Attribution

Quim Motger, Marc Oriol, Max Tiessler, Xavier Franch, and Jordi Marco. *What About Emotions? Guiding Fine-Grained Emotion Extraction from Mobile App Reviews.* 2025 IEEE 33rd International Requirements Engineering Conference (RE), pp. 6–18.

- [Paper DOI](https://doi.org/10.1109/RE63999.2025.00012)
- [Dataset and original replication resources](https://doi.org/10.6084/m9.figshare.28548638)
- [Original authors' repository materials](SourceCode/README.md)
- [Original authors' license](SourceCode/LICENSE.md)

Original data, annotations, guidelines, and replication scripts retain their authors' attribution and license notices. This README does not declare a separate project-wide license for newly authored code.
