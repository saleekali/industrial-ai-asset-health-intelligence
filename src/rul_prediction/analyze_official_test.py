
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "official_test_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "official_test_fd001"
    / "error_analysis"
)

MODEL_COLUMNS = {
    "Random Forest": {
        "raw": "random_forest_predicted_raw",
        "prediction": "random_forest_predicted",
    },
    "XGBoost": {
        "raw": "xgboost_predicted_raw",
        "prediction": "xgboost_predicted",
    },
    "LSTM": {
        "raw": "lstm_predicted_raw",
        "prediction": "lstm_predicted",
    },
}


def nasa_score(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Calculate the per-engine asymmetric NASA scoring function."""
    error = predicted - actual

    with np.errstate(over="raise", invalid="raise"):
        scores = np.where(
            error < 0,
            np.expm1(-error / 13.0),
            np.expm1(error / 10.0),
        )

    if not np.isfinite(scores).all():
        raise ValueError("NASA score calculation produced non-finite values.")

    return scores


def load_predictions() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Official test predictions not found: {INPUT_FILE}"
        )

    dataframe = pd.read_csv(INPUT_FILE)

    required_columns = {"unit_number", "actual_rul"}

    for columns in MODEL_COLUMNS.values():
        required_columns.add(columns["raw"])
        required_columns.add(columns["prediction"])

    missing = required_columns.difference(dataframe.columns)

    if missing:
        raise ValueError(
            f"Prediction file is missing required columns: {sorted(missing)}"
        )

    if dataframe.empty:
        raise ValueError("The official test prediction file is empty.")

    if dataframe["unit_number"].duplicated().any():
        raise ValueError("Duplicate engine IDs found in prediction file.")

    numeric_columns = ["actual_rul"]

    for columns in MODEL_COLUMNS.values():
        numeric_columns.extend(
            [columns["raw"], columns["prediction"]]
        )

    values = dataframe[numeric_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite prediction values detected.")

    if (dataframe["actual_rul"] < 0).any():
        raise ValueError("Actual RUL values cannot be negative.")

    return dataframe.sort_values("unit_number").reset_index(drop=True)


def build_engine_analysis(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    engine_analysis = dataframe[
        ["unit_number", "actual_rul"]
    ].copy()

    summary_rows = []
    worst_rows = []

    for model_name, columns in MODEL_COLUMNS.items():
        raw = dataframe[columns["raw"]].to_numpy(dtype=float)
        predicted = dataframe[columns["prediction"]].to_numpy(dtype=float)
        actual = dataframe["actual_rul"].to_numpy(dtype=float)

        # The clipped prediction column is used to remain consistent
        # with the official test evaluation.
        residual = predicted - actual
        absolute_error = np.abs(residual)
        squared_error = residual ** 2
        scores = nasa_score(actual, predicted)

        prefix = model_name.lower().replace(" ", "_")

        engine_analysis[f"{prefix}_predicted"] = predicted
        engine_analysis[f"{prefix}_residual"] = residual
        engine_analysis[f"{prefix}_absolute_error"] = absolute_error
        engine_analysis[f"{prefix}_nasa_score"] = scores

        summary_rows.append(
            {
                "model": model_name,
                "engines": len(actual),
                "mae": float(absolute_error.mean()),
                "rmse": float(np.sqrt(squared_error.mean())),
                "mean_error_bias": float(residual.mean()),
                "median_absolute_error": float(np.median(absolute_error)),
                "maximum_absolute_error": float(absolute_error.max()),
                "overpredictions": int((residual > 0).sum()),
                "underpredictions": int((residual < 0).sum()),
                "exact_predictions": int((residual == 0).sum()),
                "within_10_cycles": int((absolute_error <= 10).sum()),
                "within_20_cycles": int((absolute_error <= 20).sum()),
                "negative_raw_predictions": int((raw < 0).sum()),
                "total_nasa_score": float(scores.sum()),
                "mean_nasa_score": float(scores.mean()),
            }
        )

        model_worst = pd.DataFrame(
            {
                "model": model_name,
                "unit_number": dataframe["unit_number"],
                "actual_rul": actual,
                "predicted_rul": predicted,
                "residual": residual,
                "absolute_error": absolute_error,
                "nasa_score": scores,
            }
        )

        worst_rows.append(
            model_worst.nlargest(10, "absolute_error")
        )

    summary = pd.DataFrame(summary_rows)
    worst_engines = pd.concat(worst_rows, ignore_index=True)

    # RUL ranges are descriptive groups for error analysis.
    bins = [-1, 30, 60, 90, 120, 150, np.inf]
    labels = ["0-30", "31-60", "61-90", "91-120", "121-150", ">150"]

    actual_rul = dataframe["actual_rul"]
    rul_groups = pd.cut(
        actual_rul,
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    range_rows = []

    for model_name, columns in MODEL_COLUMNS.items():
        predicted = dataframe[columns["prediction"]].to_numpy(dtype=float)
        actual = actual_rul.to_numpy(dtype=float)

        temp = pd.DataFrame(
            {
                "rul_range": rul_groups,
                "actual": actual,
                "predicted": predicted,
            }
        )

        temp["absolute_error"] = np.abs(
            temp["predicted"] - temp["actual"]
        )

        temp["nasa_score"] = nasa_score(
            temp["actual"].to_numpy(),
            temp["predicted"].to_numpy(),
        )

        grouped = temp.groupby(
            "rul_range",
            observed=False,
        )

        for group_name, group in grouped:
            if group.empty:
                continue

            range_rows.append(
                {
                    "model": model_name,
                    "actual_rul_range": str(group_name),
                    "engines": len(group),
                    "mae": float(group["absolute_error"].mean()),
                    "rmse": float(
                        np.sqrt(
                            np.mean(
                                (group["predicted"] - group["actual"]) ** 2
                            )
                        )
                    ),
                    "total_nasa_score": float(group["nasa_score"].sum()),
                }
            )

    range_summary = pd.DataFrame(range_rows)

    return engine_analysis, summary, worst_engines, range_summary


def create_error_distribution_plot(
    engine_analysis: pd.DataFrame,
) -> None:

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for axis, model_name in zip(axes, MODEL_COLUMNS):
        prefix = model_name.lower().replace(" ", "_")
        residual = engine_analysis[f"{prefix}_residual"]

        axis.hist(residual, bins=15, edgecolor="black")
        axis.axvline(0, linestyle="--")
        axis.set_title(model_name)
        axis.set_xlabel("Prediction error (predicted - actual)")
        axis.set_ylabel("Number of engines")
        axis.grid(alpha=0.25)

    fig.suptitle("Official FD001 Test: Prediction Error Distribution")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "error_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def create_actual_vs_predicted_plot(
    engine_analysis: pd.DataFrame,
) -> None:

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    actual = engine_analysis["actual_rul"].to_numpy()

    for axis, model_name in zip(axes, MODEL_COLUMNS):
        prefix = model_name.lower().replace(" ", "_")
        predicted = engine_analysis[f"{prefix}_predicted"].to_numpy()

        axis.scatter(actual, predicted, alpha=0.7)
        axis.plot(
            [0, max(actual.max(), predicted.max())],
            [0, max(actual.max(), predicted.max())],
            linestyle="--",
        )

        axis.set_title(model_name)
        axis.set_xlabel("Actual RUL")
        axis.set_ylabel("Predicted RUL")
        axis.grid(alpha=0.25)

    fig.suptitle("Official FD001 Test: Actual vs Predicted RUL")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def create_nasa_contribution_plot(
    engine_analysis: pd.DataFrame,
) -> None:

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    for axis, model_name in zip(axes, MODEL_COLUMNS):
        prefix = model_name.lower().replace(" ", "_")
        score_column = f"{prefix}_nasa_score"

        top_engines = engine_analysis.nlargest(10, score_column)

        axis.bar(
            top_engines["unit_number"].astype(str),
            top_engines[score_column],
        )

        axis.set_title(model_name)
        axis.set_xlabel("Engine ID")
        axis.set_ylabel("Per-engine NASA score")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", alpha=0.25)

    fig.suptitle("Top 10 Engines Contributing to NASA Score")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "top_nasa_score_contributors.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("OFFICIAL NASA C-MAPSS FD001 ERROR ANALYSIS")
    print("=" * 65)

    dataframe = load_predictions()

    print(f"Official test engines: {len(dataframe)}")

    (
        engine_analysis,
        summary,
        worst_engines,
        range_summary,
    ) = build_engine_analysis(dataframe)

    engine_analysis.to_csv(
        OUTPUT_DIR / "engine_level_error_analysis.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "model_error_summary.csv",
        index=False,
    )

    worst_engines.to_csv(
        OUTPUT_DIR / "worst_10_engines_per_model.csv",
        index=False,
    )

    range_summary.to_csv(
        OUTPUT_DIR / "rul_range_performance.csv",
        index=False,
    )

    create_error_distribution_plot(engine_analysis)
    create_actual_vs_predicted_plot(engine_analysis)
    create_nasa_contribution_plot(engine_analysis)

    report = {
        "dataset": "NASA C-MAPSS FD001 official test set",
        "number_of_engines": int(len(dataframe)),
        "prediction_policy": (
            "Clipped predictions used for metrics, consistent with "
            "official test evaluation. Raw predictions retained in "
            "the source prediction file."
        ),
        "models": summary.to_dict(orient="records"),
        "rul_range_performance": range_summary.to_dict(orient="records"),
        "worst_engines": worst_engines.to_dict(orient="records"),
    }

    with open(
        OUTPUT_DIR / "error_analysis_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    print("\nMODEL ERROR SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nWORST 10 ENGINES PER MODEL")
    print(
        worst_engines[
            [
                "model",
                "unit_number",
                "actual_rul",
                "predicted_rul",
                "residual",
                "absolute_error",
            ]
        ].round(3).to_string(index=False)
    )

    print("\nPERFORMANCE BY ACTUAL RUL RANGE")
    print(range_summary.round(4).to_string(index=False))

    print("\nSAVED OUTPUTS")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"- {path.name}")

    print("\nOfficial test error analysis completed successfully.")


if __name__ == "__main__":
    main()
