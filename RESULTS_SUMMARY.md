# Results Summary: Fine-Grained Emotion Classification

**Repository:** [CMPE-252-Final-Project](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project)  
**Source commit:** [`fb7c5e5`](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/commit/fb7c5e529be52a4de20beac86dc78c0de0946daf) — December 1, 2026, “Updated with TensorFlow Neural Networks - training curves by Epoch”  
**Documentation reviewed:** December 11, 2026

This report summarizes saved outputs in the two notebooks at the source commit. It does not substitute earlier local runs, retrain models, or generate new LLM annotations. Values use the notebook's displayed precision unless explicitly identified as arithmetic derived from displayed values.

All **92 chart occurrences** are retained: **15** from the main notebook, **13** from `LLM_Baseline.ipynb`, and **64** existing PNG files from the replication package. They represent **79 unique image hashes**; duplicates are retained because they occur in different source locations. Multi-panel plots remain intact. The original notebooks and existing repository images are unchanged.

## Main Findings

- Paper reproduction recovers final human agreement of about **0.694** and combined LLM paper-compatible precision/recall/F1 of **70.68% / 66.80% / 68.68%**.
- Among the recorded eight-label supervised approaches, the **grouped-CV regularized SVM has the highest test macro-F1: 0.3650** and rare-emotion macro-F1 of **0.1056**. It was selected using development folds, not by maximizing the test table.
- Class weighting improves test macro-F1 from **0.3287 to 0.3434**, although micro-F1 declines slightly.
- Emotion-specific threshold tuning improves validation macro-F1 from **0.3654 to 0.4450** but reduces test macro-F1 from **0.3434 to 0.3277**. This pattern is consistent with validation-specific overfitting, with sampling variation also a concern.
- The TensorFlow extension provides genuine epoch loss/F1 curves. Its test macro-F1 is **0.1295**; it is substantially weaker than the SVM. Low training and validation F1 indicate poor fit/underfitting, not a successful correction simply because the gap is small.

## 1. Dataset and Evaluation Scope

The released data contains **1,112 annotated sentence records**, ten Google Play categories, and 257 applications after normalization of 259 raw application names. There are 1,108 distinct sentence strings. Across ten annotation labels, the released total is **1,274**, whereas the paper reports 1,272: Trust is 152 rather than 151, and Disgust is 50 rather than 49. The annotations are retained rather than altered to match the paper.

| Label | Released count |
| --- | ---: |
| Joy | 372 |
| Trust | 152 |
| Fear | 24 |
| Surprise | 54 |
| Sadness | 303 |
| Disgust | 50 |
| Anger | 27 |
| Anticipation | 182 |
| Neutral | 88 |
| Reject | 22 |

The supervised task uses only the eight emotions. It excludes all 22 Reject-marked records, retains 86 Neutral-only examples as eight-zero targets, and preserves emotion labels on mixed Neutral/emotion records. No predicted emotion is not proof of Neutral.

| Partition | Before exclusions | Eligible supervised records |
| --- | ---: | ---: |
| Training | 775 | 761 |
| Validation | 169 | 166 |
| Test | 168 | 163 |

Shared review IDs and normalized repeated sentences are grouped before splitting. The grouping does not hold out complete applications, so these results do not establish performance on wholly unseen apps. The small rare-label test supports are Fear **2**, Anger **4**, Surprise **10**, and Disgust **11**.

Paper-reproduction scores use all 1,112 records and ten labels. Supervised results use 163 held-out records and eight labels. They are **not directly comparable as a single ML-versus-LLM ranking**.

<a id="chart-m01"></a>

### M01. Dataset emotion-label distribution

![Dataset emotion-label distribution](docs/results/charts/m_01_cell_005.png)

*M01 · Emotion_Classification_Project.ipynb, cell 6 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m04"></a>

### M04. Sentences per application

![Sentences per application](docs/results/charts/m_04_cell_039.png)

*M04 · Emotion_Classification_Project.ipynb, cell 40 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m05"></a>

### M05. Emotion distribution across grouped partitions

![Emotion distribution across grouped partitions](docs/results/charts/m_05_cell_052.png)

*M05 · Emotion_Classification_Project.ipynb, cell 53 (one-based), output 3. Original image bytes preserved.*

## 2. Published Human and LLM Evaluations

The main notebook reads released annotations for three runs each of GPT-4o, Mistral Large, and Gemini 2.0 Flash. Two-stage voting first combines runs within each model, then combines the three model consensuses. Pairwise agreement is aggregated over shared annotation iterations.

| Metric | Published target | Saved reproduced result |
| --- | ---: | ---: |
| Final mean human-pair kappa | Approximately 0.69 | 0.694 |
| Combined LLM precision | 70.68% | 70.68% |
| Combined LLM recall | 66.81% | 66.80% |
| Combined LLM paper-compatible F1 | 68.69% | 68.68% |

The saved Table IV check reports a match at printed precision for all per-label percentages. Table V is reproduced using the inferred paper convention for its F1 column, an arithmetic mean of precision and recall. This is not standard F1. The supervised experiments use standard F1 throughout.

The full-dataset combined LLM result also has standard micro-F1 **68.436%**, macro-F1 **58.338%**, and support-weighted F1 **68.156%** in the main notebook. Keep these separate from paper-compatible F1.

Historical time and cost are workbook-based reproductions, not current provider pricing or newly measured bills. Saved annotation-only total costs are approximately €268.4196 for a human-rater equivalent, €1.1465 for GPT, €0.8307 for Mistral, and €0.0485 for Gemini; guideline-processing costs are recorded separately. Human time conventions differ from a simple throughput measurement and are documented in the source code.

<a id="chart-m06"></a>

### M06. Reproduced LLM precision, recall and F1

![Reproduced LLM precision, recall and F1](docs/results/charts/m_06_cell_077.png)

*M06 · Emotion_Classification_Project.ipynb, cell 78 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m07"></a>

### M07. Human agreement across annotation iterations

![Human agreement across annotation iterations](docs/results/charts/m_07_cell_094.png)

*M07 · Emotion_Classification_Project.ipynb, cell 95 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m08"></a>

### M08. Pairwise human and LLM agreement

![Pairwise human and LLM agreement](docs/results/charts/m_08_cell_094.png)

*M08 · Emotion_Classification_Project.ipynb, cell 95 (one-based), output 2. Original image bytes preserved.*

## 3. Supervised Results on the Same 163 Test Records

Precision, recall, and F1 are fractions between zero and one. Macro-F1 averages the eight emotions equally. Rare macro-F1 averages Fear, Anger, Disgust, and Surprise. Lower Hamming loss is better.

| Approach | Micro precision | Micro recall | Micro-F1 | Macro-F1 | Rare macro-F1 | Hamming loss ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Prevalence baseline | 0.2362 | 0.8508 | 0.3697 | 0.1865 | 0.0000 | 0.4026 |
| Logistic Regression | 0.8226 | 0.2818 | 0.4198 | 0.1907 | 0.0000 | 0.1081 |
| Unweighted Linear SVM | 0.7250 | 0.4807 | 0.5781 | 0.3287 | 0.0417 | 0.0974 |
| Balanced SVM | 0.6741 | 0.5028 | 0.5759 | 0.3434 | 0.0742 |  |
| Balanced SVM + tuned thresholds | 0.5604 | 0.5635 | 0.5620 | 0.3277 | 0.0662 | 0.1219 |
| Grouped-CV regularized SVM | 0.5810 | 0.5746 | 0.5778 | 0.3650 | 0.1056 | 0.1166 |
| TensorFlow neural network | 0.2270 | 0.6133 | 0.3313 | 0.1295 | 0.0120 | 0.3436 |

The regularized SVM has the highest recorded **macro-F1**. The unweighted SVM has slightly higher **micro-F1** (0.5781 versus 0.5778), and LR has higher precision but much lower recall. A single winner across every metric is not supported.

Experiment 3 searches 12 LR/SVM configurations using unigrams or unigrams/bigrams and C in {0.5, 1, 2}. Validation selects unigrams/C=2 for LR and unigrams/bigrams/C=2 for SVM. TF-IDF is fitted only on the fitting partition. The prevalence rule predicts emotions reaching 10% prevalence in training; its high recall comes with low precision.

<a id="chart-m09"></a>

### M09. Experiment 3: eight-emotion F1 comparison

![Experiment 3: eight-emotion F1 comparison](docs/results/charts/m_09_cell_111.png)

*M09 · Emotion_Classification_Project.ipynb, cell 112 (one-based), output 2. Original image bytes preserved.*

## 4. Class Weighting and Rare Emotions

Experiment 4 changes only the selected SVM's class weights to `balanced`, keeping feature settings and default score thresholds fixed. The weights use training-label counts.

| Metric | Unweighted SVM | Balanced SVM |
| --- | ---: | ---: |
| Validation macro-F1 | 0.3511 | 0.3654 |
| Test micro-F1 | 0.5781 | 0.5759 |
| Test macro-F1 | 0.3287 | 0.3434 |
| Test rare macro-F1 | 0.0417 | 0.0742 |

Weighting improves test Joy and Surprise F1, leaves Trust and Anticipation F1 unchanged, and reduces Sadness and Disgust F1. Fear and Anger remain at zero. The balanced SVM is selected using validation macro-F1, with micro-F1 as tie-breaker.

<a id="chart-m10"></a>

### M10. Experiment 4: effect of balanced class weights

![Experiment 4: effect of balanced class weights](docs/results/charts/m_10_cell_129.png)

*M10 · Emotion_Classification_Project.ipynb, cell 130 (one-based), output 4. Original image bytes preserved.*

## 5. Emotion-Specific Thresholds

Experiment 5 searches grid values from 0.10 to 0.90 in increments of 0.05, plus the original decision boundary. For Linear SVM, each grid value is mapped linearly across that emotion's validation decision-score range; it is neither a probability nor a percentile. The selected raw cutoffs are frozen before test scoring.

The objective maximizes validation F1 with at least 40% validation precision and a positive prediction. Fear has no feasible candidate in the specified grid and is explicitly assigned an abstention policy. This does not prove no possible cutoff could work. A validation precision constraint is not a test precision guarantee.

| Metric | Default balanced SVM | Tuned thresholds |
| --- | ---: | ---: |
| Validation macro-F1 | 0.3654 | 0.4450 |
| Validation rare macro-F1 | 0.1548 | 0.2549 |
| Test macro-F1 | 0.3434 | 0.3277 |
| Test rare macro-F1 | 0.0742 | 0.0662 |
| Test micro precision | 0.6741 | 0.5604 |
| Test micro recall | 0.5028 | 0.5635 |

No rare emotion improves its test F1. Surprise declines from 0.1429 to 0.1111, Disgust stays at 0.1538, and Fear/Anger remain zero. Sadness improves, but the overall macro-F1 change is negative.

The validation gain (+0.0796) paired with the test decrease (−0.0157) is consistent with fitting the small validation sample too closely. These single-split differences do not establish statistical significance.

<a id="chart-m11"></a>

### M11. Experiment 5: default versus tuned emotion F1

![Experiment 5: default versus tuned emotion F1](docs/results/charts/m_11_cell_152.png)

*M11 · Emotion_Classification_Project.ipynb, cell 153 (one-based), output 2. Original image bytes preserved.*

<a id="chart-m12"></a>

### M12. Experiment 5: validation versus test macro F1

![Experiment 5: validation versus test macro F1](docs/results/charts/m_12_cell_152.png)

*M12 · Emotion_Classification_Project.ipynb, cell 153 (one-based), output 3. Original image bytes preserved.*

## 6. Grouped-CV Regularization and TensorBoard Monitoring

The extension compares seven fixed balanced-SVM configurations using **three grouped folds within the original training partition**. Smaller vocabularies, unigrams, `min_df=2`, and smaller C discourage excessive fit. The reference uses C=2, bigrams, 5,000 features, and `min_df=1`.

A one-standard-error heuristic selects a simpler candidate close to the highest mean development-fold macro-F1. It is not a significance/equivalence test. The selected candidate is **C=0.1, unigrams, maximum 1,000 features, min_df=2**. Its mean fold macro-F1 is **0.3777**, compared with **0.2903** for the reference. It retains the standard zero SVM cutoff.

| Partition / measure | Balanced baseline | Regularized SVM |
| --- | ---: | ---: |
| Training macro-F1 | 1.0000 | 0.9070 |
| Validation macro-F1 | 0.3654 | 0.4348 |
| Test macro-F1 | 0.3434 | 0.3650 |
| Train minus validation macro-F1 | 0.6346 | 0.4722 |
| Test rare macro-F1 | 0.0742 | 0.1056 |
| Test Hamming loss ↓ | 0.1028 | 0.1166 |

The gap decreases by **0.1624** using displayed values, but remains large. Test precision and Hamming loss worsen even though macro-F1 and recall improve. This is reduced overfitting with tradeoffs, not elimination of overfitting.

| Rare emotion | Balanced SVM F1 | Regularized SVM F1 |
| --- | ---: | ---: |
| Fear | 0.0000 | 0.0000 |
| Anger | 0.0000 | 0.0000 |
| Surprise | 0.1429 | 0.2222 |
| Disgust | 0.1538 | 0.2000 |

The grouped learning curve's held-out macro-F1 rises from **0.2618** at 25% of training-fold groups to **0.3777** at 100%. The 25% point averages **two** usable folds; subsequent points average three. A missing-class subset is skipped, so the first point has a different coverage base.

TensorBoard tracks scalar metrics from sklearn through TensorFlow summary writers. SVM snapshots are not epochs. Its learning-curve horizontal axis is training-group percentage, while cross-validation plots use fold or candidate number.

<a id="chart-m13"></a>

### M13. Regularized SVM grouped learning curve

![Regularized SVM grouped learning curve](docs/results/charts/m_13_cell_178.png)

*M13 · Emotion_Classification_Project.ipynb, cell 179 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m14"></a>

### M14. Regularized SVM performance and generalization gap

![Regularized SVM performance and generalization gap](docs/results/charts/m_14_cell_180.png)

*M14 · Emotion_Classification_Project.ipynb, cell 181 (one-based), output 1. Original image bytes preserved.*

## 7. TensorFlow Neural Network and Genuine Epoch Curves

The latest commit adds training by epoch with a small Keras network: training-only TF-IDF (maximum 1,000 features, `min_df=2`), 32 hidden units, 50% dropout, L2=0.01, eight sigmoid outputs, Adam at 0.001, and batch size 32. Its balanced binary cross-entropy weights come from training labels.

Training is limited to 100 epochs. Early stopping uses minimum validation loss with patience 10 and restores the best weights. **63 epochs were recorded; epoch 53 was restored.** Test data is evaluated after the network is frozen, not during epoch selection.

The callback measures training and validation after each epoch with the same epoch-end weights and dropout disabled. Loss includes balanced binary cross-entropy plus L2. A dashed line marks the restored epoch; the curves continue through the last attempted epoch.

| Neural network partition | Micro precision | Micro recall | Micro-F1 | Macro-F1 | Rare macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 0.2129 | 0.6007 | 0.3144 | 0.1233 | 0.0122 |
| Validation | 0.2088 | 0.6047 | 0.3104 | 0.1211 | 0.0118 |
| Test | 0.2270 | 0.6133 | 0.3313 | 0.1295 | 0.0120 |

The training–validation macro-F1 gap is only **0.0022**, but both scores are weak. This is consistent with underfitting/poor classification performance rather than a successful solution. Falling weighted loss does not directly maximize F1 at the fixed 0.5 cutoff. The balanced SVM's test macro-F1 is 0.3434 and the regularized SVM's is 0.3650, both above the network's 0.1295.

At the restored epoch, the network has recall 1.0 for Joy, Sadness, and Anger, but low precision; the remaining five emotions have zero F1. The saved table implies that Joy and Anger are predicted for essentially every test record, while Sadness is predicted for nearly every record. This broad prediction pattern helps explain the poor precision and rare-emotion F1.

The last five displayed epoch rows are epochs 59–63; their DataFrame indices are 58–62. Those indices are not an extra metric. Final results use restored epoch 53, explaining why final scores differ from the tail rows.

<a id="chart-m15"></a>

### M15. TensorFlow neural network epoch loss and F1 curves

![TensorFlow neural network epoch loss and F1 curves](docs/results/charts/m_15_cell_190.png)

*M15 · Emotion_Classification_Project.ipynb, cell 191 (one-based), output 1. Original image bytes preserved.*

## 8. Interactive Inference and Practical Issues

Experiment 6 accepts a review and predicts one or more emotions with the fitted SVM. The neural extension has its own TF-IDF/Keras input helper. These demonstrations have no ground-truth labels and do not measure accuracy.

The committed SVM input cell still prints a fixed example's classification after the entered review's classification. Its recorded example shows “lovely app” → Joy, then prints Sadness for the fixed example under “Predicted overall emotion(s).” That final line is not the entered review's result. This documentation identifies the issue without changing notebook code.

TensorBoard server status 200 means the server responded; it does not prove metric events exist. Run score/training cells before opening the dashboard. Rerunning a setup cell creates a new timestamped log folder, so the dashboard must follow the same run. The committed neural dashboard checks for event files and uses a dynamically allocated port with a Colab iframe.

## 9. Supporting LLM Notebook: Separate Metric Conventions

`LLM_Baseline.ipynb` retains consensus-label statistics, correlation plots, agreement, and model confusion matrices on the full ten-label dataset. Its per-label F1 values average to approximately **0.5654 for GPT**, **0.5129 for Mistral**, and **0.5646 for Gemini**.

The upstream `correctness.py` labels a simple mean across the ten emotion rows as “Weighted Average”; that row is actually an unweighted label mean. Its “Non-weighted Average” computes macro metrics across binary 0/1 values after flattening the label matrix, including the negative class. It is not the eight-/ten-emotion macro-F1 used elsewhere. Preserve the charts, but do not treat those aggregate labels as interchangeable with the main notebook's paper-compatible or supervised scores.

Confusion-style figures are retained exactly as produced by their source scripts. Their presence does not make every aggregation convention identical across notebooks.

## 10. Limits and Reproducibility

- The corpus is small and imbalanced; rare-label estimates can change substantially with one or two predictions.
- The historical test set has already been inspected. Development-only selection in code does not undo human adaptation to earlier test results.
- There are no statistical significance tests or uncertainty intervals establishing universal superiority.
- The primary notebook has **197 cells** and the supporting notebook has **11 cells**; neither contains a saved Python error output. A fresh end-to-end run was not performed for this documentation review.
- The saved runtime reports TensorFlow **2.21.0** and scikit-learn **1.6.1**. Setup code installs TensorFlow 2.20.0 only if absent; do not mistake that conditional installer for the observed run version.
- Runtime CSVs, models, and TensorBoard event directories are not all committed. This report summarizes saved notebook outputs, not recovered model artifacts.
- The main reproduction section expects an external `emotion_replication` helper bundle containing `replication.py` and `supplementary.py`. Those helpers are not tracked as standalone files in this repository. The authors' `SourceCode/ReplicationPackage` and original ZIP are present, but should not be described as a verified drop-in substitute for that helper bundle.
- The upstream requirements describe the authors' scripts, not a complete current TensorFlow environment. Colab upload/mount/input steps still need interactive setup.

## Complete Chart Preservation

All images below are originals, not redrawn charts. Notebook charts are exported under `docs/results/charts/`; existing repository PNG files keep their original paths. Each occurrence has a source and byte hash in [the chart manifest](docs/results/chart_manifest.json). [Provenance](docs/results/provenance.json) and [extracted metrics](docs/results/supervised_metrics.csv) accompany the report.

### Historical Exploratory Charts

These earlier models use a random 80/20 split and ten labels. Their charts are preserved for completeness; their scores are not the later eight-label grouped benchmark.

<a id="chart-m02"></a>

### M02. Exploratory ten-label Logistic Regression scores

![Exploratory ten-label Logistic Regression scores](docs/results/charts/m_02_cell_015.png)

*M02 · Emotion_Classification_Project.ipynb, cell 16 (one-based), output 1. Original image bytes preserved.*

<a id="chart-m03"></a>

### M03. Exploratory ten-label Logistic Regression versus SVM

![Exploratory ten-label Logistic Regression versus SVM](docs/results/charts/m_03_cell_023.png)

*M03 · Emotion_Classification_Project.ipynb, cell 24 (one-based), output 2. Original image bytes preserved.*

### Supporting Notebook Charts

The following 13 charts preserve every saved image output from `LLM_Baseline.ipynb`.

<a id="chart-l01"></a>

### L01. GPT consensus emotion correlations

![GPT consensus emotion correlations](docs/results/charts/l_01_cell_006.png)

*L01 · LLM_Baseline.ipynb, cell 7 (one-based), output 1. Original image bytes preserved.*

<a id="chart-l02"></a>

### L02. GPT consensus emotion distribution

![GPT consensus emotion distribution](docs/results/charts/l_02_cell_006.png)

*L02 · LLM_Baseline.ipynb, cell 7 (one-based), output 2. Original image bytes preserved.*

<a id="chart-l03"></a>

### L03. GPT consensus emotions per review

![GPT consensus emotions per review](docs/results/charts/l_03_cell_006.png)

*L03 · LLM_Baseline.ipynb, cell 7 (one-based), output 3. Original image bytes preserved.*

<a id="chart-l04"></a>

### L04. Mistral consensus emotion correlations

![Mistral consensus emotion correlations](docs/results/charts/l_04_cell_006.png)

*L04 · LLM_Baseline.ipynb, cell 7 (one-based), output 5. Original image bytes preserved.*

<a id="chart-l05"></a>

### L05. Mistral consensus emotion distribution

![Mistral consensus emotion distribution](docs/results/charts/l_05_cell_006.png)

*L05 · LLM_Baseline.ipynb, cell 7 (one-based), output 6. Original image bytes preserved.*

<a id="chart-l06"></a>

### L06. Mistral consensus emotions per review

![Mistral consensus emotions per review](docs/results/charts/l_06_cell_006.png)

*L06 · LLM_Baseline.ipynb, cell 7 (one-based), output 7. Original image bytes preserved.*

<a id="chart-l07"></a>

### L07. Gemini consensus emotion correlations

![Gemini consensus emotion correlations](docs/results/charts/l_07_cell_006.png)

*L07 · LLM_Baseline.ipynb, cell 7 (one-based), output 9. Original image bytes preserved.*

<a id="chart-l08"></a>

### L08. Gemini consensus emotion distribution

![Gemini consensus emotion distribution](docs/results/charts/l_08_cell_006.png)

*L08 · LLM_Baseline.ipynb, cell 7 (one-based), output 10. Original image bytes preserved.*

<a id="chart-l09"></a>

### L09. Gemini consensus emotions per review

![Gemini consensus emotions per review](docs/results/charts/l_09_cell_006.png)

*L09 · LLM_Baseline.ipynb, cell 7 (one-based), output 11. Original image bytes preserved.*

<a id="chart-l10"></a>

### L10. Supporting LLM baseline: human and LLM agreement

![Supporting LLM baseline: human and LLM agreement](docs/results/charts/l_10_cell_008.png)

*L10 · LLM_Baseline.ipynb, cell 9 (one-based), output 3. Original image bytes preserved.*

<a id="chart-l11"></a>

### L11. GPT consensus confusion matrix

![GPT consensus confusion matrix](docs/results/charts/l_11_cell_010.png)

*L11 · LLM_Baseline.ipynb, cell 11 (one-based), output 2. Original image bytes preserved.*

<a id="chart-l12"></a>

### L12. Mistral consensus confusion matrix

![Mistral consensus confusion matrix](docs/results/charts/l_12_cell_010.png)

*L12 · LLM_Baseline.ipynb, cell 11 (one-based), output 5. Original image bytes preserved.*

<a id="chart-l13"></a>

### L13. Gemini consensus confusion matrix

![Gemini consensus confusion matrix](docs/results/charts/l_13_cell_010.png)

*L13 · LLM_Baseline.ipynb, cell 11 (one-based), output 8. Original image bytes preserved.*

### Original Replication-Package Chart Archive

These 64 figures are existing repository files, including archived script outputs and supporting human/LLM analyses. They remain separate from the supervised result tables above. Repeated figures are intentionally retained at their source locations.

<details>
<summary>R01 — correctness / gemini-2-0-flash / confusion_matrix_heatmap.png</summary>

<a id="chart-r01"></a>

### R01. correctness / gemini-2-0-flash / confusion_matrix_heatmap.png

![correctness / gemini-2-0-flash / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/gemini-2-0-flash/confusion_matrix_heatmap.png)

*R01 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/gemini-2-0-flash/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R02 — correctness / gpt-4o / confusion_matrix_heatmap.png</summary>

<a id="chart-r02"></a>

### R02. correctness / gpt-4o / confusion_matrix_heatmap.png

![correctness / gpt-4o / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/gpt-4o/confusion_matrix_heatmap.png)

*R02 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/gpt-4o/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R03 — correctness / mistral-large-2411 / confusion_matrix_heatmap.png</summary>

<a id="chart-r03"></a>

### R03. correctness / mistral-large-2411 / confusion_matrix_heatmap.png

![correctness / mistral-large-2411 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/mistral-large-2411/confusion_matrix_heatmap.png)

*R03 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/correctness/mistral-large-2411/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R04 — kappa / agreement-statistics-ALL_heatmap.png</summary>

<a id="chart-r04"></a>

### R04. kappa / agreement-statistics-ALL_heatmap.png

![kappa / agreement-statistics-ALL_heatmap.png](SourceCode/ReplicationPackage/data/COPY/evaluation/kappa/agreement-statistics-ALL_heatmap.png)

*R04 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/kappa/agreement-statistics-ALL_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R05 — statistics / gemini-2-0-flash / emotion_correlation_heatmaps.png</summary>

<a id="chart-r05"></a>

### R05. statistics / gemini-2-0-flash / emotion_correlation_heatmaps.png

![statistics / gemini-2-0-flash / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotion_correlation_heatmaps.png)

*R05 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R06 — statistics / gemini-2-0-flash / emotion_distribution_pie.png</summary>

<a id="chart-r06"></a>

### R06. statistics / gemini-2-0-flash / emotion_distribution_pie.png

![statistics / gemini-2-0-flash / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotion_distribution_pie.png)

*R06 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R07 — statistics / gemini-2-0-flash / emotions_per_review_hist.png</summary>

<a id="chart-r07"></a>

### R07. statistics / gemini-2-0-flash / emotions_per_review_hist.png

![statistics / gemini-2-0-flash / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotions_per_review_hist.png)

*R07 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gemini-2-0-flash/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R08 — statistics / gpt-4o / emotion_correlation_heatmaps.png</summary>

<a id="chart-r08"></a>

### R08. statistics / gpt-4o / emotion_correlation_heatmaps.png

![statistics / gpt-4o / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotion_correlation_heatmaps.png)

*R08 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R09 — statistics / gpt-4o / emotion_distribution_pie.png</summary>

<a id="chart-r09"></a>

### R09. statistics / gpt-4o / emotion_distribution_pie.png

![statistics / gpt-4o / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotion_distribution_pie.png)

*R09 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R10 — statistics / gpt-4o / emotions_per_review_hist.png</summary>

<a id="chart-r10"></a>

### R10. statistics / gpt-4o / emotions_per_review_hist.png

![statistics / gpt-4o / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotions_per_review_hist.png)

*R10 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/gpt-4o/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R11 — statistics / mistral-large-2411 / emotion_correlation_heatmaps.png</summary>

<a id="chart-r11"></a>

### R11. statistics / mistral-large-2411 / emotion_correlation_heatmaps.png

![statistics / mistral-large-2411 / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotion_correlation_heatmaps.png)

*R11 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R12 — statistics / mistral-large-2411 / emotion_distribution_pie.png</summary>

<a id="chart-r12"></a>

### R12. statistics / mistral-large-2411 / emotion_distribution_pie.png

![statistics / mistral-large-2411 / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotion_distribution_pie.png)

*R12 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R13 — statistics / mistral-large-2411 / emotions_per_review_hist.png</summary>

<a id="chart-r13"></a>

### R13. statistics / mistral-large-2411 / emotions_per_review_hist.png

![statistics / mistral-large-2411 / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotions_per_review_hist.png)

*R13 · Original repository chart: `SourceCode/ReplicationPackage/data/COPY/evaluation/statistics/mistral-large-2411/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R14 — correctness / llm / LLM / confusion_matrix_heatmap.png</summary>

<a id="chart-r14"></a>

### R14. correctness / llm / LLM / confusion_matrix_heatmap.png

![correctness / llm / LLM / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/LLM/confusion_matrix_heatmap.png)

*R14 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/LLM/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R15 — correctness / llm / gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r15"></a>

### R15. correctness / llm / gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3 / confusion_matrix_heatmap.png

![correctness / llm / gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3/confusion_matrix_heatmap.png)

*R15 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R16 — correctness / llm / gemini-2-0-flash-1 / confusion_matrix_heatmap.png</summary>

<a id="chart-r16"></a>

### R16. correctness / llm / gemini-2-0-flash-1 / confusion_matrix_heatmap.png

![correctness / llm / gemini-2-0-flash-1 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-1/confusion_matrix_heatmap.png)

*R16 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-1/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R17 — correctness / llm / gemini-2-0-flash-2 / confusion_matrix_heatmap.png</summary>

<a id="chart-r17"></a>

### R17. correctness / llm / gemini-2-0-flash-2 / confusion_matrix_heatmap.png

![correctness / llm / gemini-2-0-flash-2 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-2/confusion_matrix_heatmap.png)

*R17 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-2/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R18 — correctness / llm / gemini-2-0-flash-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r18"></a>

### R18. correctness / llm / gemini-2-0-flash-3 / confusion_matrix_heatmap.png

![correctness / llm / gemini-2-0-flash-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-3/confusion_matrix_heatmap.png)

*R18 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gemini-2-0-flash-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R19 — correctness / llm / gpt-4o-1-gpt-4o-2-gpt-4o-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r19"></a>

### R19. correctness / llm / gpt-4o-1-gpt-4o-2-gpt-4o-3 / confusion_matrix_heatmap.png

![correctness / llm / gpt-4o-1-gpt-4o-2-gpt-4o-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-1-gpt-4o-2-gpt-4o-3/confusion_matrix_heatmap.png)

*R19 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-1-gpt-4o-2-gpt-4o-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R20 — correctness / llm / gpt-4o-1 / confusion_matrix_heatmap.png</summary>

<a id="chart-r20"></a>

### R20. correctness / llm / gpt-4o-1 / confusion_matrix_heatmap.png

![correctness / llm / gpt-4o-1 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-1/confusion_matrix_heatmap.png)

*R20 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-1/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R21 — correctness / llm / gpt-4o-2 / confusion_matrix_heatmap.png</summary>

<a id="chart-r21"></a>

### R21. correctness / llm / gpt-4o-2 / confusion_matrix_heatmap.png

![correctness / llm / gpt-4o-2 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-2/confusion_matrix_heatmap.png)

*R21 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-2/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R22 — correctness / llm / gpt-4o-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r22"></a>

### R22. correctness / llm / gpt-4o-3 / confusion_matrix_heatmap.png

![correctness / llm / gpt-4o-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-3/confusion_matrix_heatmap.png)

*R22 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/gpt-4o-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R23 — correctness / llm / mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r23"></a>

### R23. correctness / llm / mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3 / confusion_matrix_heatmap.png

![correctness / llm / mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3/confusion_matrix_heatmap.png)

*R23 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R24 — correctness / llm / mistral-large-2411-1 / confusion_matrix_heatmap.png</summary>

<a id="chart-r24"></a>

### R24. correctness / llm / mistral-large-2411-1 / confusion_matrix_heatmap.png

![correctness / llm / mistral-large-2411-1 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-1/confusion_matrix_heatmap.png)

*R24 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-1/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R25 — correctness / llm / mistral-large-2411-2 / confusion_matrix_heatmap.png</summary>

<a id="chart-r25"></a>

### R25. correctness / llm / mistral-large-2411-2 / confusion_matrix_heatmap.png

![correctness / llm / mistral-large-2411-2 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-2/confusion_matrix_heatmap.png)

*R25 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-2/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R26 — correctness / llm / mistral-large-2411-3 / confusion_matrix_heatmap.png</summary>

<a id="chart-r26"></a>

### R26. correctness / llm / mistral-large-2411-3 / confusion_matrix_heatmap.png

![correctness / llm / mistral-large-2411-3 / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-3/confusion_matrix_heatmap.png)

*R26 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/correctness/llm/mistral-large-2411-3/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R27 — kappa / agreement-statistics-ALL_heatmap.png</summary>

<a id="chart-r27"></a>

### R27. kappa / agreement-statistics-ALL_heatmap.png

![kappa / agreement-statistics-ALL_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/agreement-statistics-ALL_heatmap.png)

*R27 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/agreement-statistics-ALL_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R28 — kappa / agreement-statistics_heatmap.png</summary>

<a id="chart-r28"></a>

### R28. kappa / agreement-statistics_heatmap.png

![kappa / agreement-statistics_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/agreement-statistics_heatmap.png)

*R28 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/agreement-statistics_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R29 — kappa / human / agreement-statistics-Ann_1-Ann_2-Ann_3-Ann_4-Ann_5_heatmap.png</summary>

<a id="chart-r29"></a>

### R29. kappa / human / agreement-statistics-Ann_1-Ann_2-Ann_3-Ann_4-Ann_5_heatmap.png

![kappa / human / agreement-statistics-Ann_1-Ann_2-Ann_3-Ann_4-Ann_5_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/human/agreement-statistics-Ann_1-Ann_2-Ann_3-Ann_4-Ann_5_heatmap.png)

*R29 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/human/agreement-statistics-Ann_1-Ann_2-Ann_3-Ann_4-Ann_5_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R30 — kappa / llm / agreement-statistics-gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3_heatmap.png</summary>

<a id="chart-r30"></a>

### R30. kappa / llm / agreement-statistics-gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3_heatmap.png

![kappa / llm / agreement-statistics-gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3_heatmap.png)

*R30 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-gemini-2-0-flash-1-gemini-2-0-flash-2-gemini-2-0-flash-3_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R31 — kappa / llm / agreement-statistics-gpt-4o-1-gpt-4o-2-gpt-4o-3_heatmap.png</summary>

<a id="chart-r31"></a>

### R31. kappa / llm / agreement-statistics-gpt-4o-1-gpt-4o-2-gpt-4o-3_heatmap.png

![kappa / llm / agreement-statistics-gpt-4o-1-gpt-4o-2-gpt-4o-3_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-gpt-4o-1-gpt-4o-2-gpt-4o-3_heatmap.png)

*R31 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-gpt-4o-1-gpt-4o-2-gpt-4o-3_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R32 — kappa / llm / agreement-statistics-mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3_heatmap.png</summary>

<a id="chart-r32"></a>

### R32. kappa / llm / agreement-statistics-mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3_heatmap.png

![kappa / llm / agreement-statistics-mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3_heatmap.png)

*R32 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/kappa/llm/agreement-statistics-mistral-large-2411-1-mistral-large-2411-2-mistral-large-2411-3_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R33 — statistics / human / emotion_correlation_heatmaps.png</summary>

<a id="chart-r33"></a>

### R33. statistics / human / emotion_correlation_heatmaps.png

![statistics / human / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotion_correlation_heatmaps.png)

*R33 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R34 — statistics / human / emotion_distribution_pie.png</summary>

<a id="chart-r34"></a>

### R34. statistics / human / emotion_distribution_pie.png

![statistics / human / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotion_distribution_pie.png)

*R34 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R35 — statistics / human / emotions_per_review_hist.png</summary>

<a id="chart-r35"></a>

### R35. statistics / human / emotions_per_review_hist.png

![statistics / human / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotions_per_review_hist.png)

*R35 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/human/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R36 — statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r36"></a>

### R36. statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotion_correlation_heatmaps.png)

*R36 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R37 — statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r37"></a>

### R37. statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotion_distribution_pie.png)

*R37 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R38 — statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r38"></a>

### R38. statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gemini-2-0-flash-1-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotions_per_review_hist.png)

*R38 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-1-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R39 — statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r39"></a>

### R39. statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotion_correlation_heatmaps.png)

*R39 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R40 — statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r40"></a>

### R40. statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotion_distribution_pie.png)

*R40 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R41 — statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r41"></a>

### R41. statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gemini-2-0-flash-2-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotions_per_review_hist.png)

*R41 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-2-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R42 — statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r42"></a>

### R42. statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotion_correlation_heatmaps.png)

*R42 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R43 — statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r43"></a>

### R43. statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotion_distribution_pie.png)

*R43 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R44 — statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r44"></a>

### R44. statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gemini-2-0-flash-3-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotions_per_review_hist.png)

*R44 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gemini-2-0-flash-3-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R45 — statistics / llm / analysis_output_gpt-4o-1-annotations / confusion_matrix_heatmap.png</summary>

<a id="chart-r45"></a>

### R45. statistics / llm / analysis_output_gpt-4o-1-annotations / confusion_matrix_heatmap.png

![statistics / llm / analysis_output_gpt-4o-1-annotations / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/confusion_matrix_heatmap.png)

*R45 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R46 — statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r46"></a>

### R46. statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotion_correlation_heatmaps.png)

*R46 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R47 — statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r47"></a>

### R47. statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gpt-4o-1-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotion_distribution_pie.png)

*R47 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R48 — statistics / llm / analysis_output_gpt-4o-1-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r48"></a>

### R48. statistics / llm / analysis_output_gpt-4o-1-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gpt-4o-1-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotions_per_review_hist.png)

*R48 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-1-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R49 — statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r49"></a>

### R49. statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotion_correlation_heatmaps.png)

*R49 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R50 — statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r50"></a>

### R50. statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gpt-4o-2-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotion_distribution_pie.png)

*R50 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R51 — statistics / llm / analysis_output_gpt-4o-2-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r51"></a>

### R51. statistics / llm / analysis_output_gpt-4o-2-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gpt-4o-2-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotions_per_review_hist.png)

*R51 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-2-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R52 — statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r52"></a>

### R52. statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotion_correlation_heatmaps.png)

*R52 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R53 — statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r53"></a>

### R53. statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_gpt-4o-3-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotion_distribution_pie.png)

*R53 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R54 — statistics / llm / analysis_output_gpt-4o-3-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r54"></a>

### R54. statistics / llm / analysis_output_gpt-4o-3-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_gpt-4o-3-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotions_per_review_hist.png)

*R54 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_gpt-4o-3-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R55 — statistics / llm / analysis_output_mistral-large-2411-1-annotations / confusion_matrix_heatmap.png</summary>

<a id="chart-r55"></a>

### R55. statistics / llm / analysis_output_mistral-large-2411-1-annotations / confusion_matrix_heatmap.png

![statistics / llm / analysis_output_mistral-large-2411-1-annotations / confusion_matrix_heatmap.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/confusion_matrix_heatmap.png)

*R55 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/confusion_matrix_heatmap.png`. Original image bytes preserved.*

</details>

<details>
<summary>R56 — statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r56"></a>

### R56. statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotion_correlation_heatmaps.png)

*R56 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R57 — statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r57"></a>

### R57. statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotion_distribution_pie.png)

*R57 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R58 — statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r58"></a>

### R58. statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_mistral-large-2411-1-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotions_per_review_hist.png)

*R58 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-1-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R59 — statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r59"></a>

### R59. statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotion_correlation_heatmaps.png)

*R59 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R60 — statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r60"></a>

### R60. statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotion_distribution_pie.png)

*R60 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R61 — statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r61"></a>

### R61. statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_mistral-large-2411-2-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotions_per_review_hist.png)

*R61 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-2-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

<details>
<summary>R62 — statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_correlation_heatmaps.png</summary>

<a id="chart-r62"></a>

### R62. statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_correlation_heatmaps.png

![statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_correlation_heatmaps.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotion_correlation_heatmaps.png)

*R62 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotion_correlation_heatmaps.png`. Original image bytes preserved.*

</details>

<details>
<summary>R63 — statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_distribution_pie.png</summary>

<a id="chart-r63"></a>

### R63. statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_distribution_pie.png

![statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotion_distribution_pie.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotion_distribution_pie.png)

*R63 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotion_distribution_pie.png`. Original image bytes preserved.*

</details>

<details>
<summary>R64 — statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotions_per_review_hist.png</summary>

<a id="chart-r64"></a>

### R64. statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotions_per_review_hist.png

![statistics / llm / analysis_output_mistral-large-2411-3-annotations / emotions_per_review_hist.png](SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotions_per_review_hist.png)

*R64 · Original repository chart: `SourceCode/ReplicationPackage/data/evaluation/statistics/llm/analysis_output_mistral-large-2411-3-annotations/emotions_per_review_hist.png`. Original image bytes preserved.*

</details>

## Sources

- [Pinned repository snapshot](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/tree/fb7c5e529be52a4de20beac86dc78c0de0946daf)
- [Main notebook](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/blob/fb7c5e529be52a4de20beac86dc78c0de0946daf/Emotion_Classification_Project.ipynb)
- [Supporting LLM notebook](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/blob/fb7c5e529be52a4de20beac86dc78c0de0946daf/LLM_Baseline.ipynb)
- [Upstream correctness aggregation code](https://github.com/tiramisuuuuuuu/CMPE-252-Final-Project/blob/fb7c5e529be52a4de20beac86dc78c0de0946daf/SourceCode/ReplicationPackage/code/evaluation/correctness.py)
- [Original research paper](https://doi.org/10.1109/RE63999.2025.00012)
- [Original dataset and replication resources](https://doi.org/10.6084/m9.figshare.28548638)

Preserve upstream attribution and the repository's [authors' license](SourceCode/LICENSE.md). This documentation does not declare a separate license for newly authored project code.
