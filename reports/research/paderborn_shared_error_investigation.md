# Investigation of Bearings Misclassified by All Three Models

## Objective

Investigate the vibration-feature characteristics of the seven bearings misclassified by Random Forest, XGBoost and 1D CNN.

## Method

- Used the existing bearing-level feature table.
- Compared each failed bearing against the six healthy bearings.
- Comparisons were performed separately for each operating condition.
- Calculated standardized differences using the healthy group mean and sample standard deviation.
- Summarised absolute differences across the four conditions.

## Shared-error bearings

| Bearing | Actual fault | RF prediction | XGBoost prediction | CNN prediction |
|---|---|---:|---:|---:|
| K002 | healthy | 2 | 2 | 2 |
| KA03 | outer_race | 2 | 2 | 2 |
| KB27 | combined_inner_outer | 1 | 1 | 2 |
| KI07 | inner_race | 1 | 1 | 0 |
| KI05 | inner_race | 0 | 0 | 0 |
| KI21 | inner_race | 1 | 1 | 1 |
| KI04 | inner_race | 1 | 1 | 1 |

## Most distinctive features

### K002
- crest_factor: median absolute standardized difference = 1.313; mean signed difference = 1.449.
- kurtosis: median absolute standardized difference = 0.811; mean signed difference = 1.000.
- dominant_frequency_hz: median absolute standardized difference = 0.791; mean signed difference = -0.483.

### KA03
- spectral_entropy: median absolute standardized difference = 2.886; mean signed difference = -3.956.
- crest_factor: median absolute standardized difference = 2.214; mean signed difference = -2.269.
- kurtosis: median absolute standardized difference = 1.592; mean signed difference = -1.653.

### KB27
- spectral_entropy: median absolute standardized difference = 2.062; mean signed difference = -2.333.
- crest_factor: median absolute standardized difference = 1.800; mean signed difference = -1.698.
- kurtosis: median absolute standardized difference = 1.514; mean signed difference = -1.475.

### KI04
- spectral_entropy: median absolute standardized difference = 1.224; mean signed difference = -1.284.
- kurtosis: median absolute standardized difference = 1.126; mean signed difference = -1.057.
- rms: median absolute standardized difference = 0.757; mean signed difference = 0.593.

### KI05
- crest_factor: median absolute standardized difference = 1.788; mean signed difference = 1.611.
- skewness: median absolute standardized difference = 0.871; mean signed difference = 0.651.
- spectral_entropy: median absolute standardized difference = 0.812; mean signed difference = -0.461.

### KI07
- skewness: median absolute standardized difference = 1.289; mean signed difference = -0.788.
- dominant_frequency_hz: median absolute standardized difference = 0.791; mean signed difference = -0.788.
- crest_factor: median absolute standardized difference = 0.690; mean signed difference = 0.848.

### KI21
- spectral_entropy: median absolute standardized difference = 2.394; mean signed difference = -2.932.
- crest_factor: median absolute standardized difference = 2.026; mean signed difference = -1.939.
- kurtosis: median absolute standardized difference = 1.522; mean signed difference = -1.525.

## Interpretation limitations

- The six healthy bearings form a small reference group.
- Standardized differences are descriptive, not hypothesis tests.
- Repeated operating-condition observations from the same bearing are not independent bearings.
- Feature deviations do not establish the physical cause of a classification error.
- The shared errors may reflect overlapping feature distributions, but this analysis alone cannot prove that explanation.
- No model was retrained or modified in this investigation.

## Output files

- `shared_error_feature_comparison.csv`: detailed condition-level feature comparisons.
- `shared_error_feature_summary.csv`: feature deviations summarised across conditions.
- `shared_error_model_predictions.csv`: the seven shared model errors.
