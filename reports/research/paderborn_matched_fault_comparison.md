# Matched Fault Comparison: Difficult vs Correctly Classified Bearings

## Objective

Compare bearings misclassified by all three models with bearings of the same actual fault class for which at least one model produced the correct classification.

## Method

- Used bearing-level features across four operating conditions.
- Difficult group: all three models were incorrect.
- Comparison group: at least one of the three models was correct.
- Comparisons were performed within actual fault class and operating condition.
- Reported group medians and their difference (difficult minus comparison).

## Group membership

| Actual class | Difficult bearings | Comparison bearings |
|---|---:|---:|
| healthy | 1 | 5 |
| outer_race | 1 | 11 |
| inner_race | 4 | 7 |
| combined_inner_outer | 1 | 2 |

## Interpretation

A positive median difference means the difficult group has a higher median feature value than the comparison group. A negative difference means it has a lower median.

These differences are descriptive, not statistical significance tests. The groups are small, particularly for combined faults. Bearings, rather than individual recordings, are the independent comparison units.

The comparison group includes bearings correctly classified by at least one model; it does not mean all three models agreed.

## Output files

- `matched_fault_bearing_features.csv`: bearing-level feature data with group membership.
- `matched_fault_feature_differences.csv`: class- and condition-specific median comparisons.
- `bearing_group_membership.csv`: model predictions and group labels.

No models were retrained or modified.