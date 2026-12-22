# NASA C-MAPSS FD001 — Dataset Profile and Quality Assessment

## 1. Dataset Overview

**Dataset:** NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)  
**Subset:** FD001  
**Application:** Predictive Maintenance and Remaining Useful Life (RUL) Prediction  
**Data type:** Multivariate time-series data  
**Operating conditions:** One (Sea Level)  
**Fault modes:** One (HPC Degradation)

FD001 contains run-to-failure engine trajectories for training and incomplete engine trajectories for testing. The objective is to predict the remaining operational cycles before engine failure.

## 2. Dataset Structure

| Property | Training | Testing |
|---|---:|---:|
| Observations | 20,631 | 13,096 |
| Columns | 26 | 26 |
| Engine units | 100 | 100 |
| Minimum observed cycle | 1 | 1 |
| Maximum observed cycle | 362 | 303 |

The accompanying RUL file contains 100 target values, one for each test engine.

### 2.1 Original Files

- `train_FD001.txt` — Training trajectories
- `test_FD001.txt` — Test trajectories
- `RUL_FD001.txt` — True remaining useful life values for test engines
- `readme.txt` — Original dataset documentation

The original ZIP archive is retained in the raw data directory.

## 3. Column Definitions

The dataset contains 26 columns.

| Column range | Python column names | Description |
|---|---|---|
| 1 | `unit_number` | Engine identifier |
| 2 | `cycle` | Operational cycle |
| 3–5 | `setting_1` to `setting_3` | Operational settings |
| 6–26 | `sensor_1` to `sensor_21` | Sensor measurements |

The original text files do not contain column headers. Meaningful column names are assigned during data loading.

## 4. Experimental Scenario

According to the supplied NASA documentation:

- Each time series represents a different engine.
- Engines have different initial wear and manufacturing variations.
- Three operational settings influence engine performance.
- Sensor measurements contain noise.
- Training trajectories continue until system failure.
- Test trajectories end before system failure.
- The prediction objective is the number of remaining operational cycles before failure.

The FD001 subset represents one operating condition and one fault mode: High Pressure Compressor (HPC) degradation.

## 5. Data Quality Assessment

The following checks were performed on both training and test datasets.

| Quality check | Training | Testing |
|---|---:|---:|
| Missing values | 0 | 0 |
| Duplicate rows | 0 | 0 |
| Infinite values | 0 | 0 |
| Engine count | 100 | 100 |
| Non-increasing cycle transitions | 0 | 0 |

**Assessment:** Both datasets passed the initial data quality checks.

### 5.1 Training Engine Cycle Statistics

| Statistic | Cycle count |
|---|---:|
| Mean trajectory length | 206.31 |
| Standard deviation | 46.34 |
| Minimum | 128 |
| Median | 199 |
| Maximum | 362 |

Each training engine starts at cycle 1.

### 5.2 Constant Columns

The following seven columns have only one unique value in both training and test datasets:

- `setting_3`
- `sensor_1`
- `sensor_5`
- `sensor_10`
- `sensor_16`
- `sensor_18`
- `sensor_19`

These columns have no observed variation in FD001.

**Planned treatment:** Document these columns and exclude them from appropriate modelling feature sets. Preserve all original columns in the raw datasets.

## 6. RUL Target Assessment

The test RUL file was checked against the number of test engines.

| Validation | Result |
|---|---:|
| Test engine count | 100 |
| RUL target count | 100 |
| Minimum RUL | 7 cycles |
| Maximum RUL | 145 cycles |
| Missing RUL values | 0 |

The number of RUL targets matches the number of test engines.

Training RUL targets will be derived from the training trajectories using the maximum observed cycle for each engine.

## 7. Dataset Configuration Comparison

The original documentation describes four configurations:

| Dataset | Training engines | Test engines | Operating conditions | Fault modes |
|---|---:|---:|---:|---|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 248 | 249 | 6 | 2 |

FD001 is selected as the initial RUL modelling subset. The other configurations are retained for potential future experiments.

## 8. Data Preparation Principles

The following principles will guide subsequent processing:

1. Preserve all original raw files.
2. Perform transformations only on copies of the original data.
3. Assign documented column names during loading.
4. Calculate training RUL using engine-specific maximum cycles.
5. Align test RUL targets with their corresponding test engines.
6. Document constant-column handling.
7. Prevent information leakage between training and validation.
8. Use engine-aware data splitting.
9. Save processed datasets separately from raw datasets.
10. Maintain reproducible preprocessing steps.

## 9. Dataset Limitations

- The dataset is based on simulated turbofan engine degradation.
- It does not represent every real-world aircraft engine operating environment.
- Sensor measurements contain noise.
- Initial engine wear and manufacturing variation are not directly known.
- FD001 represents only one operating condition and one fault mode.

Results should therefore be interpreted within the limitations of the simulated dataset.

## 10. Reference

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, Colorado, October 2008.

## 11. Project Status

**Dataset acquisition:** Completed  
**Initial structural inspection:** Completed  
**Training data quality assessment:** Completed  
**Test data quality assessment:** Completed  
**RUL target count validation:** Completed  
**Preprocessing pipeline:** Not yet implemented  
**Model development:** Not yet started

---

*Document purpose: Maintain a reproducible record of the NASA C-MAPSS FD001 dataset investigation for the Industrial AI project.*