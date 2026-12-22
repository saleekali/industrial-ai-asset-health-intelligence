
"""
Improved LSTM Uncertainty and Reliability Analysis
NASA C-MAPSS FD001

Calibration:
- Uses 20 held-out validation engines.
- Simulates an operating engine by selecting one pseudo-censored
  observation per validation engine.
- Selects the observation using a reproducible random RUL quantile
  between the 10th and 90th percentiles of that engine's available
  sequence RUL values.
- Uses MC Dropout to estimate prediction variability.
- Uses uncertainty-scaled split-conformal calibration.

Final evaluation:
- Uses the official NASA FD001 test set only after calibration.
- Uses each test engine's final observed sequence.
- Does not use official test labels for calibration or tuning.

Limitations:
- Only 20 independent validation engines are available.
- Pseudo-censoring does not guarantee that the validation and test
  observation distributions are identical.
- MC Dropout standard deviation is not a complete measure of
  predictive uncertainty.
"""

from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from src.data.load_nasa import load_fd001
from src.preprocessing.rul import add_test_rul

from src.rul_prediction.lstm_sequences import (
    build_lstm_datasets,
    create_engine_sequences,
)


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "lstm_fd001.pth"

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "lstm_fd001_scaler.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "lstm_uncertainty_pseudocensored_fd001"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_MC_SAMPLES = 100
BATCH_SIZE = 64

COVERAGE_LEVELS = [0.90, 0.95]

RANDOM_SEED = 42

LOWER_RUL_QUANTILE = 0.10
UPPER_RUL_QUANTILE = 0.90

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# =========================================================
# MODEL ARCHITECTURE
# Must match the saved LSTM checkpoint.
# =========================================================

class RUL_LSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        final_output = output[:, -1, :]

        prediction = self.regressor(final_output)

        return prediction.squeeze(1)


# =========================================================
# LOAD MODEL AND SCALER
# =========================================================

def load_model():

    print("\nLoading trained LSTM model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found: {SCALER_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model = RUL_LSTM(
        input_size=int(checkpoint["input_size"]),
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    scaler = joblib.load(SCALER_PATH)

    model.eval()

    print(f"Device: {DEVICE}")
    print(f"Input features: {checkpoint['input_size']}")
    print(f"Hidden size: {checkpoint['hidden_size']}")
    print(f"LSTM layers: {checkpoint['num_layers']}")
    print(f"Dropout: {checkpoint['dropout']}")
    print(f"Sequence length: {checkpoint['sequence_length']}")
    print(f"Best epoch: {checkpoint['best_epoch']}")

    return model, scaler, checkpoint


# =========================================================
# MONTE CARLO DROPOUT
# =========================================================

def mc_dropout_predictions(
    model,
    X,
    n_samples=N_MC_SAMPLES,
):

    print(
        f"\nGenerating {n_samples} Monte Carlo predictions..."
    )

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 3:
        raise ValueError(
            f"Expected 3D input, received {X.shape}"
        )

    predictions = []

    # Enable dropout during inference.
    model.train()

    with torch.inference_mode():

        for sample in range(n_samples):

            sample_predictions = []

            for start in range(0, len(X), BATCH_SIZE):

                end = start + BATCH_SIZE

                batch = torch.tensor(
                    X[start:end],
                    dtype=torch.float32,
                    device=DEVICE,
                )

                output = model(batch)

                sample_predictions.append(
                    output.cpu().numpy()
                )

            predictions.append(
                np.concatenate(sample_predictions)
            )

            if (sample + 1) % 20 == 0:
                print(
                    f"Completed {sample + 1}/{n_samples}"
                )

    model.eval()

    predictions = np.asarray(predictions)

    prediction_mean = predictions.mean(axis=0)

    prediction_std = predictions.std(
        axis=0,
        ddof=1,
    )

    return prediction_mean, prediction_std


# =========================================================
# PREPARE PSEUDO-CENSORED VALIDATION DATA
# =========================================================

def prepare_validation_calibration_data(checkpoint):

    print("\nPreparing pseudo-censored validation data...")

    data = build_lstm_datasets(
        sequence_length=int(checkpoint["sequence_length"])
    )

    X_validation = data["X_validation"]

    y_validation = np.asarray(
        data["y_validation"],
        dtype=np.float64,
    )

    metadata = data["validation_metadata"].copy()

    feature_columns = data["feature_columns"]

    validation_engine_ids = data["validation_engine_ids"]

    # Verify features match the saved checkpoint.
    if feature_columns != checkpoint["feature_columns"]:
        raise ValueError(
            "Validation feature columns do not match checkpoint."
        )

    if len(feature_columns) != int(checkpoint["input_size"]):
        raise ValueError(
            "Validation feature count does not match checkpoint."
        )

    if len(X_validation) != len(y_validation):
        raise ValueError(
            "Validation sequence and target counts differ."
        )

    if len(metadata) != len(y_validation):
        raise ValueError(
            "Validation metadata and target counts differ."
        )

    if "actual_rul" not in metadata.columns:
        raise ValueError(
            "Expected actual_rul in validation metadata."
        )

    if not np.isfinite(X_validation).all():
        raise ValueError(
            "Validation sequences contain non-finite values."
        )

    rng = np.random.default_rng(RANDOM_SEED)

    selected_positions = []

    selected_records = []

    print("\nSelecting one pseudo-censored observation per engine...")

    for engine_id in sorted(validation_engine_ids):

        engine_positions = np.flatnonzero(
            metadata["unit_number"].to_numpy() == engine_id
        )

        if len(engine_positions) == 0:
            raise ValueError(
                f"No sequences found for validation engine {engine_id}."
            )

        engine_rul = metadata.iloc[
            engine_positions
        ]["actual_rul"].to_numpy(dtype=np.float64)

        if not np.isfinite(engine_rul).all():
            raise ValueError(
                f"Invalid RUL values for engine {engine_id}."
            )

        # Choose a random target RUL quantile within the
        # middle 80% of this engine's available sequence RUL.
        sampled_quantile = rng.uniform(
            LOWER_RUL_QUANTILE,
            UPPER_RUL_QUANTILE,
        )

        target_rul = float(
            np.quantile(
                engine_rul,
                sampled_quantile,
            )
        )

        # Select the actual available sequence closest to
        # the sampled target RUL.
        local_position = int(
            np.argmin(
                np.abs(engine_rul - target_rul)
            )
        )

        global_position = int(
            engine_positions[local_position]
        )

        selected_positions.append(
            global_position
        )

        record = metadata.iloc[
            global_position
        ].to_dict()

        record["sampled_rul_quantile"] = sampled_quantile

        record["target_rul_for_selection"] = target_rul

        selected_records.append(record)

    selected_positions = np.asarray(
        selected_positions,
        dtype=np.int64,
    )

    X_calibration = X_validation[
        selected_positions
    ]

    y_calibration = y_validation[
        selected_positions
    ]

    calibration_metadata = pd.DataFrame(
        selected_records
    ).reset_index(drop=True)

    # Confirm exactly one independent observation per engine.
    if len(calibration_metadata) != len(validation_engine_ids):
        raise ValueError(
            "Incorrect number of calibration observations."
        )

    if calibration_metadata["unit_number"].nunique() != len(
        validation_engine_ids
    ):
        raise ValueError(
            "Calibration contains duplicate validation engines."
        )

    if not np.isfinite(y_calibration).all():
        raise ValueError(
            "Calibration targets contain non-finite values."
        )

    print(
        f"Calibration engines: {len(X_calibration)}"
    )

    print(
        f"Calibration sequence shape: {X_calibration.shape}"
    )

    print("\nSelected validation observations:")

    print(
        calibration_metadata[
            [
                "unit_number",
                "cycle",
                "actual_rul",
                "sampled_rul_quantile",
            ]
        ].to_string(index=False)
    )

    return (
        X_calibration,
        y_calibration,
        calibration_metadata,
    )


# =========================================================
# CONFORMAL CALIBRATION
# =========================================================

def calculate_conformal_quantile(
    calibration_scores,
    coverage,
):

    scores = np.asarray(
        calibration_scores,
        dtype=np.float64,
    )

    scores = scores[np.isfinite(scores)]

    n = len(scores)

    if n == 0:
        raise ValueError(
            "No valid calibration scores."
        )

    rank = math.ceil(
        (n + 1) * coverage
    )

    # No finite distribution-free interval can be obtained
    # at this confidence level from this calibration sample
    # if the required rank exceeds the sample size.
    if rank > n:
        return float("inf")

    sorted_scores = np.sort(scores)

    return float(
        sorted_scores[rank - 1]
    )


def calibrate_intervals(
    actual,
    prediction_mean,
    prediction_std,
):

    print("\nCalibrating uncertainty intervals...")

    safe_std = np.maximum(
        prediction_std,
        1e-6,
    )

    absolute_errors = np.abs(
        actual - prediction_mean
    )

    calibration_scores = (
        absolute_errors / safe_std
    )

    calibration_results = {}

    for coverage in COVERAGE_LEVELS:

        multiplier = calculate_conformal_quantile(
            calibration_scores,
            coverage,
        )

        calibration_results[str(coverage)] = multiplier

        print(
            f"{coverage * 100:.0f}% interval multiplier: "
            f"{multiplier:.6f}"
        )

    return calibration_results, calibration_scores


# =========================================================
# PREPARE OFFICIAL NASA TEST DATA
# =========================================================

def prepare_official_test_data(
    scaler,
    checkpoint,
):

    print("\nPreparing official NASA test data...")

    train_df, test_df, rul_df = load_fd001()

    # Official labels are attached only for final evaluation.
    test_with_rul = add_test_rul(
        test_df.copy(),
        rul_df,
    )

    feature_columns = checkpoint["feature_columns"]

    sequence_length = int(
        checkpoint["sequence_length"]
    )

    # Use the saved training scaler.
    test_scaled = test_with_rul.copy()

    test_scaled[feature_columns] = scaler.transform(
        test_with_rul[feature_columns]
    )

    X_all, y_all, metadata = create_engine_sequences(
        test_scaled,
        feature_columns,
        sequence_length,
    )

    # Find the final available sequence per test engine.
    metadata_work = metadata.copy()

    metadata_work["_position"] = np.arange(
        len(metadata_work)
    )

    final_positions = (
        metadata_work.sort_values(
            ["unit_number", "cycle"]
        )
        .groupby("unit_number", sort=True)
        .tail(1)["_position"]
        .to_numpy()
    )

    final_positions = np.sort(
        final_positions
    )

    X_test = X_all[final_positions]

    y_test = np.asarray(
        y_all,
        dtype=np.float64,
    )[final_positions]

    test_metadata = (
        metadata.iloc[final_positions]
        .copy()
        .reset_index(drop=True)
    )

    if len(X_test) != 100:
        raise ValueError(
            f"Expected 100 official test engines; found {len(X_test)}."
        )

    if test_metadata["unit_number"].nunique() != 100:
        raise ValueError(
            "Expected 100 unique official test engines."
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "Official test sequences contain non-finite values."
        )

    if not np.isfinite(y_test).all():
        raise ValueError(
            "Official test targets contain non-finite values."
        )

    print(f"Official test engines: {len(X_test)}")

    print(f"Official test sequence shape: {X_test.shape}")

    return X_test, y_test, test_metadata


# =========================================================
# PREDICTION INTERVALS
# =========================================================

def evaluate_intervals(
    actual,
    prediction_mean,
    prediction_std,
    calibration_results,
):

    rows = []

    interval_data = {}

    safe_std = np.maximum(
        prediction_std,
        1e-6,
    )

    for coverage in COVERAGE_LEVELS:

        multiplier = calibration_results[
            str(coverage)
        ]

        lower = np.maximum(
            0.0,
            prediction_mean - multiplier * safe_std,
        )

        upper = np.maximum(
            lower,
            prediction_mean + multiplier * safe_std,
        )

        covered = (
            (actual >= lower)
            & (actual <= upper)
        )

        widths = upper - lower

        rows.append(
            {
                "nominal_coverage": coverage,
                "observed_coverage": float(
                    covered.mean()
                ),
                "mean_interval_width": float(
                    widths.mean()
                ),
                "median_interval_width": float(
                    np.median(widths)
                ),
                "calibration_multiplier": float(
                    multiplier
                ),
                "covered_engines": int(
                    covered.sum()
                ),
                "total_engines": int(
                    len(actual)
                ),
            }
        )

        interval_data[str(coverage)] = {
            "lower": lower,
            "upper": upper,
            "covered": covered,
            "width": widths,
        }

    return pd.DataFrame(rows), interval_data


# =========================================================
# UNCERTAINTY AND ERROR RELATIONSHIP
# =========================================================

def analyse_uncertainty_relationship(
    actual,
    prediction_mean,
    prediction_std,
):

    absolute_errors = np.abs(
        actual - prediction_mean
    )

    correlation, p_value = spearmanr(
        prediction_std,
        absolute_errors,
    )

    result = {
        "spearman_correlation": float(correlation),
        "spearman_p_value": float(p_value),
        "mean_uncertainty": float(
            prediction_std.mean()
        ),
        "median_uncertainty": float(
            np.median(prediction_std)
        ),
        "mean_absolute_error": float(
            absolute_errors.mean()
        ),
    }

    print("\nUncertainty versus absolute prediction error")

    print(
        f"Spearman correlation: {correlation:.6f}"
    )

    print(
        f"P-value: {p_value:.8g}"
    )

    return result


# =========================================================
# RISK-COVERAGE ANALYSIS
# =========================================================

def calculate_risk_coverage(
    actual,
    prediction_mean,
    prediction_std,
):

    absolute_errors = np.abs(
        actual - prediction_mean
    )

    # Lower uncertainty means higher confidence.
    order = np.argsort(
        prediction_std
    )

    sorted_errors = absolute_errors[order]

    total = len(sorted_errors)

    rows = []

    for fraction in np.arange(
        0.10,
        1.01,
        0.10,
    ):

        count = max(
            1,
            int(np.ceil(total * fraction)),
        )

        rows.append(
            {
                "retained_fraction": float(fraction),
                "retained_engines": int(count),
                "mean_absolute_error": float(
                    sorted_errors[:count].mean()
                ),
            }
        )

    return pd.DataFrame(rows)


# =========================================================
# SAVE OFFICIAL TEST PREDICTIONS
# =========================================================

def save_prediction_results(
    actual,
    prediction_mean,
    prediction_std,
    metadata,
    interval_data,
):

    results = metadata.copy()

    results["predicted_rul"] = prediction_mean

    results["actual_rul"] = actual

    results["uncertainty_std"] = prediction_std

    results["absolute_error"] = np.abs(
        actual - prediction_mean
    )

    results["signed_error"] = (
        prediction_mean - actual
    )

    for coverage in COVERAGE_LEVELS:

        key = str(coverage)

        suffix = int(coverage * 100)

        results[f"lower_{suffix}"] = (
            interval_data[key]["lower"]
        )

        results[f"upper_{suffix}"] = (
            interval_data[key]["upper"]
        )

        results[f"covered_{suffix}"] = (
            interval_data[key]["covered"]
        )

    output_path = (
        OUTPUT_DIR
        / "official_test_uncertainty_predictions.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nSaved official predictions: {output_path}"
    )

    return results


# =========================================================
# VISUALISATIONS
# =========================================================

def create_plots(
    results,
    interval_metrics,
    risk_coverage,
):

    print("\nGenerating plots...")

    # 1. Uncertainty versus error.
    plt.figure(figsize=(9, 6))

    plt.scatter(
        results["uncertainty_std"],
        results["absolute_error"],
        alpha=0.75,
    )

    plt.xlabel("MC Dropout Standard Deviation")

    plt.ylabel("Absolute RUL Prediction Error")

    plt.title(
        "Uncertainty versus Prediction Error"
    )

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "uncertainty_vs_error.png",
        dpi=300,
    )

    plt.close()

    # 2. Observed versus nominal interval coverage.
    plt.figure(figsize=(8, 5))

    x = np.arange(
        len(interval_metrics)
    )

    plt.bar(
        x,
        interval_metrics["observed_coverage"],
        label="Observed coverage",
    )

    plt.plot(
        x,
        interval_metrics["nominal_coverage"],
        marker="o",
        linestyle="--",
        label="Nominal coverage",
    )

    plt.xticks(
        x,
        [
            f"{int(value * 100)}%"
            for value in interval_metrics["nominal_coverage"]
        ],
    )

    plt.xlabel("Nominal interval coverage")

    plt.ylabel("Coverage")

    plt.title(
        "Official Test Prediction Interval Coverage"
    )

    plt.ylim(0, 1.05)

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "interval_coverage.png",
        dpi=300,
    )

    plt.close()

    # 3. Risk-coverage curve.
    plt.figure(figsize=(8, 5))

    plt.plot(
        risk_coverage["retained_fraction"],
        risk_coverage["mean_absolute_error"],
        marker="o",
    )

    plt.xlabel("Fraction of engines retained")

    plt.ylabel("Mean absolute error")

    plt.title(
        "Risk-Coverage Analysis"
    )

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "risk_coverage.png",
        dpi=300,
    )

    plt.close()

    # 4. Official test predictions and 95% intervals.
    sorted_results = results.sort_values(
        "actual_rul"
    ).reset_index(drop=True)

    x = np.arange(
        len(sorted_results)
    )

    predicted = sorted_results[
        "predicted_rul"
    ].to_numpy()

    actual = sorted_results[
        "actual_rul"
    ].to_numpy()

    lower = sorted_results[
        "lower_95"
    ].to_numpy()

    upper = sorted_results[
        "upper_95"
    ].to_numpy()

    plt.figure(figsize=(12, 6))

    plt.errorbar(
        x,
        predicted,
        yerr=[
            predicted - lower,
            upper - predicted,
        ],
        fmt="o",
        markersize=3,
        capsize=2,
        label="Prediction with 95% interval",
    )

    plt.scatter(
        x,
        actual,
        marker="x",
        s=15,
        label="Actual RUL",
    )

    plt.xlabel("Test engines sorted by actual RUL")

    plt.ylabel("Remaining Useful Life (cycles)")

    plt.title(
        "Official Test Predictions with 95% Intervals"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "official_test_95_percent_intervals.png",
        dpi=300,
    )

    plt.close()

    print("All plots saved.")


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)

    print(
        "IMPROVED LSTM UNCERTAINTY CALIBRATION"
    )

    print(
        "NASA C-MAPSS FD001"
    )

    print("=" * 70)

    print(f"Device: {DEVICE}")

    # -----------------------------------------------------
    # 1. Load previously trained model.
    # -----------------------------------------------------

    model, scaler, checkpoint = load_model()

    # -----------------------------------------------------
    # 2. Create pseudo-censored validation observations.
    # -----------------------------------------------------

    (
        X_calibration,
        y_calibration,
        calibration_metadata,
    ) = prepare_validation_calibration_data(
        checkpoint
    )

    # -----------------------------------------------------
    # 3. MC Dropout on validation observations.
    # -----------------------------------------------------

    (
        calibration_mean,
        calibration_std,
    ) = mc_dropout_predictions(
        model,
        X_calibration,
    )

    calibration_mean = np.maximum(
        calibration_mean,
        0.0,
    )

    # -----------------------------------------------------
    # 4. Calibrate intervals using validation only.
    # -----------------------------------------------------

    (
        calibration_results,
        calibration_scores,
    ) = calibrate_intervals(
        y_calibration,
        calibration_mean,
        calibration_std,
    )

    calibration_output = calibration_metadata.copy()

    calibration_output["predicted_rul"] = calibration_mean

    calibration_output["uncertainty_std"] = calibration_std

    calibration_output["absolute_error"] = np.abs(
        y_calibration - calibration_mean
    )

    calibration_output["calibration_score"] = (
        calibration_scores
    )

    calibration_output.to_csv(
        OUTPUT_DIR / "validation_calibration_scores.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 5. Prepare official test set.
    # No test labels have been used for calibration.
    # -----------------------------------------------------

    (
        X_test,
        y_test,
        test_metadata,
    ) = prepare_official_test_data(
        scaler,
        checkpoint,
    )

    # -----------------------------------------------------
    # 6. MC Dropout on official test data.
    # -----------------------------------------------------

    test_mean, test_std = mc_dropout_predictions(
        model,
        X_test,
    )

    test_mean = np.maximum(
        test_mean,
        0.0,
    )

    # -----------------------------------------------------
    # 7. Point prediction metrics.
    # -----------------------------------------------------

    absolute_errors = np.abs(
        y_test - test_mean
    )

    mae = float(
        absolute_errors.mean()
    )

    rmse = float(
        np.sqrt(
            np.mean(
                (y_test - test_mean) ** 2
            )
        )
    )

    print("\nOfficial NASA test point metrics")

    print(f"MAE: {mae:.4f}")

    print(f"RMSE: {rmse:.4f}")

    # -----------------------------------------------------
    # 8. Evaluate prediction intervals.
    # -----------------------------------------------------

    (
        interval_metrics,
        interval_data,
    ) = evaluate_intervals(
        y_test,
        test_mean,
        test_std,
        calibration_results,
    )

    print("\nOfficial test interval metrics")

    print(
        interval_metrics.to_string(index=False)
    )

    interval_metrics.to_csv(
        OUTPUT_DIR / "official_test_interval_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 9. Uncertainty-error relationship.
    # -----------------------------------------------------

    uncertainty_analysis = (
        analyse_uncertainty_relationship(
            y_test,
            test_mean,
            test_std,
        )
    )

    # -----------------------------------------------------
    # 10. Risk-coverage analysis.
    # -----------------------------------------------------

    risk_coverage = calculate_risk_coverage(
        y_test,
        test_mean,
        test_std,
    )

    print("\nRisk-coverage results")

    print(
        risk_coverage.to_string(index=False)
    )

    risk_coverage.to_csv(
        OUTPUT_DIR / "risk_coverage.csv",
        index=False,
    )

    # -----------------------------------------------------
    # 11. Save official predictions.
    # -----------------------------------------------------

    results = save_prediction_results(
        y_test,
        test_mean,
        test_std,
        test_metadata,
        interval_data,
    )

    # -----------------------------------------------------
    # 12. Generate plots.
    # -----------------------------------------------------

    create_plots(
        results,
        interval_metrics,
        risk_coverage,
    )

    # -----------------------------------------------------
    # 13. Save summary.
    # -----------------------------------------------------

    summary = {
        "dataset": "NASA C-MAPSS FD001",

        "model": "Two-layer LSTM with MC Dropout",

        "device": str(DEVICE),

        "random_seed": RANDOM_SEED,

        "mc_samples": N_MC_SAMPLES,

        "calibration": {
            "method": "Uncertainty-scaled split conformal",
            "selection": (
                "One pseudo-censored observation per validation engine"
            ),
            "selection_quantile_range": [
                LOWER_RUL_QUANTILE,
                UPPER_RUL_QUANTILE,
            ],
            "validation_engines": int(
                len(y_calibration)
            ),
            "calibration_multipliers": {
                key: (
                    value
                    if np.isfinite(value)
                    else None
                )
                for key, value in calibration_results.items()
            },
        },

        "official_test": {
            "engines": int(len(y_test)),
            "mae": mae,
            "rmse": rmse,
            "mean_prediction_uncertainty": float(
                test_std.mean()
            ),
            "median_prediction_uncertainty": float(
                np.median(test_std)
            ),
        },

        "interval_metrics": (
            interval_metrics.to_dict(
                orient="records"
            )
        ),

        "uncertainty_error_relationship": (
            uncertainty_analysis
        ),

        "methodological_limitations": [
            (
                "Calibration uses 20 independent validation engines."
            ),
            (
                "Pseudo-censoring samples one observation per engine "
                "from a reproducible range of available RUL values."
            ),
            (
                "The pseudo-censored validation distribution may differ "
                "from the official test observation distribution."
            ),
            (
                "MC Dropout standard deviation captures stochastic "
                "prediction variation, not all predictive uncertainty."
            ),
            (
                "Official test labels are used only for final evaluation."
            ),
            (
                "Observed coverage does not guarantee future coverage "
                "under distribution shift."
            ),
        ],
    }

    summary_path = (
        OUTPUT_DIR
        / "uncertainty_analysis_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    # -----------------------------------------------------
    # 14. Finish.
    # -----------------------------------------------------

    print("\n" + "=" * 70)

    print("IMPROVED UNCERTAINTY ANALYSIS COMPLETED")

    print("=" * 70)

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):

        if path.is_file():

            print(f"- {path.name}")


if __name__ == "__main__":

    main()
