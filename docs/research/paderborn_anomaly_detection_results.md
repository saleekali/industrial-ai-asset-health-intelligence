
# Paderborn Bearing Anomaly Detection — Experimental Results

## 1. Objective

Develop an unsupervised anomaly detection system capable of distinguishing healthy and damaged bearings using vibration-derived statistical and frequency-domain features.

## 2. Dataset

- Dataset: Paderborn University Bearing Dataset
- Readable recordings: 2,559
- Independent bearings: 32
- Healthy bearings: 6
- Damaged bearings: 26
- Operating conditions: 4
- One source recording could not be parsed and was documented separately.

All model evaluation splits were performed at bearing level to prevent recordings from the same bearing appearing in both training and evaluation sets.

## 3. Models investigated

- Isolation Forest
- One-Class SVM
- One-Class SVM with statistical features
- One-Class SVM with frequency-domain features
- One-Class SVM hyperparameter comparison
- Nested bearing-level One-Class SVM validation

## 4. Nested One-Class SVM validation

The final nested evaluation used:

- Outer folds: 6
- Inner folds: 3
- Candidate nu values: 0.01, 0.03, 0.05, 0.10, 0.15
- Features: 8 statistical vibration features
- Scaling: RobustScaler
- Kernel: RBF
- Training data: healthy bearings only
- Classification threshold: anomaly score greater than zero

Hyperparameter selection used mean inner balanced accuracy. Mean inner ROC-AUC was used as a tie-breaker, followed by the smaller nu value.

Each of the 32 bearings was evaluated exactly once in the outer test folds.

### Pooled out-of-fold results

| Metric | Result |
|---|---:|
| Accuracy | 90.63% |
| Balanced accuracy | 87.82% |
| Precision | 96.00% |
| Recall | 92.31% |
| F1-score | 94.12% |
| ROC-AUC | 96.79% |

### Confusion matrix

| Actual / Predicted | Healthy | Damaged |
|---|---:|---:|
| Healthy | 5 | 1 |
| Damaged | 2 | 24 |

## 5. Error investigation

Three bearings were misclassified:

- K002: healthy bearing incorrectly flagged as damaged.
- KA05: damaged bearing incorrectly classified as healthy.
- KA08: damaged bearing incorrectly classified as healthy.

The investigation showed that KA05 and KA08 had consistently lower RMS, standard deviation and peak-to-peak values than healthy reference medians across the four operating conditions.

K002 showed higher kurtosis and crest factor in the N09_M07_F10 operating condition.

These observations are descriptive and do not establish causal explanations for the errors.

## 6. Limitations

- Only six independent healthy bearings are available.
- The combined fault class and other damage subgroups are not equally represented.
- The results are specific to this dataset and evaluation design.
- Cross-validation results do not replace external validation.
- Statistical feature differences should not be interpreted as causal evidence.
- The dataset represents laboratory bearing experiments, not every real industrial operating environment.

## 7. Conclusion

The nested One-Class SVM evaluation achieved 96.79% ROC-AUC and 87.82% balanced accuracy on pooled out-of-fold bearing predictions.

The results demonstrate promising anomaly-ranking performance on the available Paderborn dataset. However, the limited number of independent healthy bearings requires caution when interpreting generalisation performance.

The anomaly detection experiments are retained as completed research results. Further model changes should be evaluated through a separately designed validation experiment rather than adjustments made solely to correct individual errors.
