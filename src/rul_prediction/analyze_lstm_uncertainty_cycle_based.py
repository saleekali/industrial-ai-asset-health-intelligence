
"""
Cycle-based pseudo-censored uncertainty calibration.
NASA C-MAPSS FD001.

Cutoff cycles are sampled from the empirical cycle distribution
of the training data. Validation RUL is never used to select
the observation.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data.load_nasa import load_fd001
from src.rul_prediction.lstm_sequences import build_lstm_datasets

from src.rul_prediction import analyze_lstm_uncertainty as base


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "lstm_uncertainty_cycle_based_fd001"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# Reuse the existing uncertainty module's functions,
# but redirect all its outputs to this new experiment.
base.OUTPUT_DIR = OUTPUT_DIR


# =========================================================
# SELECT VALIDATION OBSERVATIONS USING CYCLE ONLY
# =========================================================

def prepare_cycle_based_calibration(
    checkpoint,
):

    print("\nPreparing cycle-based calibration...")

    train_df, _, _ = load_fd001()

    data = base.build_lstm_datasets(
        sequence_length=int(checkpoint["sequence_length"])
    )

    X_validation = data["X_validation"]

    y_validation = np.asarray(
        data["y_validation"],
        dtype=np.float64,
    )

    metadata = (
        data["validation_metadata"]
        .copy()
        .reset_index(drop=True)
    )

    feature_columns = data["feature_columns"]

    validation_engine_ids = data["validation_engine_ids"]

    if feature_columns != checkpoint["feature_columns"]:
        raise ValueError(
            "Validation features do not match model checkpoint."
        )

    if len(X_validation) != len(metadata):
        raise ValueError(
            "Validation sequences and metadata do not match."
        )

    if len(y_validation) != len(metadata):
        raise ValueError(
            "Validation targets and metadata do not match."
        )

    sequence_length = int(
        checkpoint["sequence_length"]
    )

    # Use observed cycle numbers from training data only.
    # No RUL values are used to construct this distribution.
    cycle_values = train_df.loc[
        train_df["cycle"] >= sequence_length,
        "cycle",
    ].to_numpy(dtype=np.int32)

    if len(cycle_values) == 0:
        raise ValueError(
            "No eligible training cycle values found."
        )

    rng = np.random.default_rng(RANDOM_SEED)

    # Draw one cutoff independently for each validation engine.
    sampled_cutoffs = rng.choice(
        cycle_values,
        size=len(validation_engine_ids),
        replace=True,
    )

    selected_positions = []

    selected_records = []

    print(
        "\nSelecting one observation per validation engine..."
    )

    for engine_id, cutoff in zip(
        sorted(validation_engine_ids),
        sampled_cutoffs,
    ):

        engine_positions = np.flatnonzero(
            metadata["unit_number"].to_numpy() == engine_id
        )

        if len(engine_positions) == 0:
            raise ValueError(
                f"No sequences found for engine {engine_id}."
            )

        engine_metadata = metadata.iloc[
            engine_positions
        ]

        # Select the latest available sequence at or before
        # the sampled cutoff cycle.
        eligible = engine_metadata[
            engine_metadata["cycle"] <= cutoff
        ]

        if eligible.empty:
            raise ValueError(
                f"No eligible sequence for engine {engine_id} "
                f"at cutoff {cutoff}."
            )

        selected_row_index = eligible["cycle"].idxmax()

        selected_position = int(
            selected_row_index
        )

        selected_positions.append(
            selected_position
        )

        selected_record = metadata.iloc[
            selected_position
        ].to_dict()

        selected_cycle = int(
            selected_record["cycle"]
        )

        final_available_cycle = int(
            engine_metadata["cycle"].max()
        )

        selected_record["sampled_cutoff_cycle"] = int(
            cutoff
        )

        selected_record["final_available_cycle"] = (
            final_available_cycle
        )

        selected_record["cutoff_reached"] = (
            selected_cycle == int(cutoff)
        )

        selected_record["ended_before_cutoff"] = (
            final_available_cycle < int(cutoff)
        )

        selected_records.append(
            selected_record
        )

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

    if calibration_metadata["unit_number"].nunique() != len(
        validation_engine_ids
    ):
        raise ValueError(
            "Calibration must contain one observation per engine."
        )

    if not np.isfinite(X_calibration).all():
        raise ValueError(
            "Calibration sequences contain non-finite values."
        )

    if not np.isfinite(y_calibration).all():
        raise ValueError(
            "Calibration targets contain non-finite values."
        )

    print(
        f"\nCalibration engines: {len(X_calibration)}"
    )

    print(
        f"Sequence shape: {X_calibration.shape}"
    )

    print("\nSelected observations:")

    print(
        calibration_metadata[
            [
                "unit_number",
                "sampled_cutoff_cycle",
                "cycle",
                "actual_rul",
                "cutoff_reached",
                "ended_before_cutoff",
            ]
        ].to_string(index=False)
    )

    reached_count = int(
        calibration_metadata["cutoff_reached"].sum()
    )

    ended_count = int(
        calibration_metadata["ended_before_cutoff"].sum()
    )

    print(
        f"\nCutoff cycle reached exactly: "
        f"{reached_count}/{len(calibration_metadata)}"
    )

    print(
        f"Engine ended before sampled cutoff: "
        f"{ended_count}/{len(calibration_metadata)}"
    )

    return (
        X_calibration,
        y_calibration,
        calibration_metadata,
    )


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 70)

    print(
        "CYCLE-BASED LSTM UNCERTAINTY CALIBRATION"
    )

    print(
        "NASA C-MAPSS FD001"
    )

    print("=" * 70)

    # -----------------------------------------------------
    # 1. Load existing trained model.
    # -----------------------------------------------------

    model, scaler, checkpoint = base.load_model()

    # -----------------------------------------------------
    # 2. Select validation observations using cycle only.
    # -----------------------------------------------------

    (
        X_calibration,
        y_calibration,
        calibration_metadata,
    ) = prepare_cycle_based_calibration(
        checkpoint
    )

    # -----------------------------------------------------
    # 3. MC Dropout on validation observations.
    # -----------------------------------------------------

    (
        calibration_mean,
        calibration_std,
    ) = base.mc_dropout_predictions(
        model,
        X_calibration,
    )

    calibration_mean = np.maximum(
        calibration_mean,
        0.0,
    )

    # -----------------------------------------------------
    # 4. Calibrate using validation data only.
    # -----------------------------------------------------

    (
        calibration_results,
        calibration_scores,
    ) = base.calibrate_intervals(
        y_calibration,
        calibration_mean,
        calibration_std,
    )

    calibration_output = calibration_metadata.copy()

    calibration_output["predicted_rul"] = (
        calibration_mean
    )

    calibration_output["uncertainty_std"] = (
        calibration_std
    )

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
    # 5. Prepare official NASA test set.
    # -----------------------------------------------------

    (
        X_test,
        y_test,
        test_metadata,
    ) = base.prepare_official_test_data(
        scaler,
        checkpoint,
    )

    # -----------------------------------------------------
    # 6. MC Dropout on official test set.
    # -----------------------------------------------------

    test_mean, test_std = base.mc_dropout_predictions(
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
    ) = base.evaluate_intervals(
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
        base.analyse_uncertainty_relationship(
            y_test,
            test_mean,
            test_std,
        )
    )

    # -----------------------------------------------------
    # 10. Risk-coverage analysis.
    # -----------------------------------------------------

    risk_coverage = base.calculate_risk_coverage(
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

    results = base.save_prediction_results(
        y_test,
        test_mean,
        test_std,
        test_metadata,
        interval_data,
    )

    # -----------------------------------------------------
    # 12. Generate plots.
    # -----------------------------------------------------

    base.create_plots(
        results,
        interval_metrics,
        risk_coverage,
    )

    # -----------------------------------------------------
    # 13. Save experiment summary.
    # -----------------------------------------------------

    summary = {
        "dataset": "NASA C-MAPSS FD001",

        "experiment": "Cycle-based pseudo-censored calibration",

        "model": "Two-layer LSTM with MC Dropout",

        "random_seed": RANDOM_SEED,

        "mc_samples": base.N_MC_SAMPLES,

        "calibration_method": (
            "Uncertainty-scaled split conformal"
        ),

        "cutoff_selection": (
            "Random sampling from empirical training cycle distribution"
        ),

        "validation_engine_count": int(
            len(y_calibration)
        ),

        "cutoff_reached_exactly": int(
            calibration_metadata["cutoff_reached"].sum()
        ),

        "ended_before_cutoff": int(
            calibration_metadata["ended_before_cutoff"].sum()
        ),

        "calibration_multipliers": {
            key: (
                value if np.isfinite(value) else None
            )
            for key, value in calibration_results.items()
        },

        "official_test": {
            "engine_count": int(len(y_test)),
            "mae": mae,
            "rmse": rmse,
        },

        "interval_metrics": (
            interval_metrics.to_dict(
                orient="records"
            )
        ),

        "uncertainty_error_relationship": (
            uncertainty_analysis
        ),

        "limitations": [
            (
                "Only 20 independent validation engines "
                "are available for calibration."
            ),
            (
                "The cutoff distribution is derived from "
                "training cycle observations."
            ),
            (
                "Some validation engines may end before "
                "their sampled cutoff and are flagged."
            ),
            (
                "The pseudo-censoring procedure is a retrospective "
                "simulation, not a fully prospective deployment test."
            ),
            (
                "MC Dropout standard deviation does not capture "
                "all sources of predictive uncertainty."
            ),
            (
                "Official test labels are used only for final evaluation."
            ),
        ],
    }

    with open(
        OUTPUT_DIR / "uncertainty_analysis_summary.json",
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

    print(
        "CYCLE-BASED UNCERTAINTY EXPERIMENT COMPLETED"
    )

    print("=" * 70)

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.iterdir()):

        if path.is_file():
            print(f"- {path.name}")


if __name__ == "__main__":

    main()
