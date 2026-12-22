
from pathlib import Path

import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "paderborn_all_features.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT / "experiments" / "paderborn_svm_nested_validation"
)

FEATURES = [
    "signal_mean",
    "rms",
    "standard_deviation",
    "peak_to_peak",
    "kurtosis",
    "skewness",
    "crest_factor",
    "peak_amplitude",
]

NU_VALUES = [0.01, 0.03, 0.05, 0.10, 0.15]

OUTER_FOLDS = 6
INNER_FOLDS = 3
RANDOM_STATE = 42


def fit_and_score(train_df, validation_df, nu):
    """Fit on healthy training recordings and score validation bearings."""
    healthy_train = train_df[train_df["health_label"] == 0]

    scaler = RobustScaler()
    X_train = scaler.fit_transform(
        healthy_train[FEATURES].to_numpy(dtype=float)
    )

    X_validation = scaler.transform(
        validation_df[FEATURES].to_numpy(dtype=float)
    )

    model = OneClassSVM(
        kernel="rbf",
        nu=nu,
        gamma="scale",
    )
    model.fit(X_train)

    validation_scores = -model.decision_function(X_validation)

    scored = validation_df[
        ["bearing_id", "health_label"]
    ].copy()

    scored["anomaly_score"] = validation_scores

    return (
        scored.groupby("bearing_id")
        .agg(
            actual_label=("health_label", "first"),
            anomaly_score=("anomaly_score", "median"),
        )
        .reset_index()
    )


def evaluate_predictions(results):
    y_true = results["actual_label"].to_numpy()
    scores = results["anomaly_score"].to_numpy()
    y_pred = (scores > 0).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required = ["bearing_id", "health_label", *FEATURES]

    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Missing values found.")

    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values found.")

    # Confirm that every bearing has exactly one health label.
    label_counts = df.groupby("bearing_id")["health_label"].nunique()
    if (label_counts != 1).any():
        raise ValueError("Inconsistent health labels within bearings.")

    # One row per independent bearing for stratified splitting.
    bearing_table = (
        df.groupby("bearing_id")
        .agg(health_label=("health_label", "first"))
        .reset_index()
    )

    bearing_ids = bearing_table["bearing_id"].to_numpy()
    labels = bearing_table["health_label"].to_numpy()

    if len(bearing_table) != 32:
        print(
            f"WARNING: expected 32 bearings, found {len(bearing_table)}."
        )

    if len(np.unique(labels)) != 2:
        raise ValueError("Both healthy and damaged bearings are required.")

    outer_splitter = StratifiedKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []
    selection_results = []
    out_of_fold_predictions = []

    print("NESTED ONE-CLASS SVM VALIDATION")
    print("=" * 70)
    print(f"Independent bearings: {len(bearing_table)}")
    print(f"Healthy bearings: {(labels == 0).sum()}")
    print(f"Damaged bearings: {(labels == 1).sum()}")
    print(f"Features: {len(FEATURES)}")
    print(f"Outer folds: {OUTER_FOLDS}")
    print(f"Inner folds: {INNER_FOLDS}")
    print(f"Candidate nu values: {NU_VALUES}")

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splitter.split(bearing_ids, labels), start=1
    ):
        outer_train_ids = bearing_ids[outer_train_idx]
        outer_test_ids = bearing_ids[outer_test_idx]

        outer_train = df[
            df["bearing_id"].isin(outer_train_ids)
        ].copy()

        outer_test = df[
            df["bearing_id"].isin(outer_test_ids)
        ].copy()

        train_bearing_table = bearing_table[
            bearing_table["bearing_id"].isin(outer_train_ids)
        ].reset_index(drop=True)

        inner_splitter = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + outer_fold,
        )

        inner_scores_by_nu = {nu: [] for nu in NU_VALUES}

        print(f"\nOUTER FOLD {outer_fold}/{OUTER_FOLDS}")
        print(
            "Test bearings:",
            ", ".join(sorted(outer_test_ids)),
        )

        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            inner_splitter.split(
                train_bearing_table["bearing_id"],
                train_bearing_table["health_label"],
            ),
            start=1,
        ):
            inner_train_ids = train_bearing_table.iloc[
                inner_train_idx
            ]["bearing_id"].to_numpy()

            inner_val_ids = train_bearing_table.iloc[
                inner_val_idx
            ]["bearing_id"].to_numpy()

            inner_train = outer_train[
                outer_train["bearing_id"].isin(inner_train_ids)
            ]

            inner_validation = outer_train[
                outer_train["bearing_id"].isin(inner_val_ids)
            ]

            for nu in NU_VALUES:
                validation_results = fit_and_score(
                    inner_train,
                    inner_validation,
                    nu,
                )

                metrics = evaluate_predictions(validation_results)

                inner_scores_by_nu[nu].append(metrics)

                selection_results.append({
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "nu": nu,
                    "validation_bearings": len(validation_results),
                    **metrics,
                })

        # Select nu using inner balanced accuracy.
        # ROC-AUC breaks ties; smaller nu breaks remaining ties.
        selection_summary = {}

        for nu, values in inner_scores_by_nu.items():
            selection_summary[nu] = {
                "mean_balanced_accuracy": float(
                    np.mean([
                        item["balanced_accuracy"]
                        for item in values
                    ])
                ),
                "mean_roc_auc": float(
                    np.mean([
                        item["roc_auc"]
                        for item in values
                    ])
                ),
            }

        selected_nu = max(
            NU_VALUES,
            key=lambda value: (
                selection_summary[value]["mean_balanced_accuracy"],
                selection_summary[value]["mean_roc_auc"],
                -value,
            ),
        )

        # Refit on all healthy bearings in the outer training set.
        outer_results = fit_and_score(
            outer_train,
            outer_test,
            selected_nu,
        )

        outer_metrics = evaluate_predictions(outer_results)

        fold_results.append({
            "outer_fold": outer_fold,
            "selected_nu": selected_nu,
            "outer_test_bearings": len(outer_results),
            **outer_metrics,
        })

        outer_results["outer_fold"] = outer_fold
        outer_results["selected_nu"] = selected_nu
        outer_results["predicted_label"] = (
            outer_results["anomaly_score"] > 0
        ).astype(int)

        out_of_fold_predictions.append(outer_results)

        print("Inner selection:", selection_summary)
        print(f"Selected nu: {selected_nu}")
        print(
            f"Outer balanced accuracy: "
            f"{outer_metrics['balanced_accuracy']:.3f} | "
            f"Recall: {outer_metrics['recall']:.3f} | "
            f"ROC-AUC: {outer_metrics['roc_auc']:.3f}"
        )

    fold_df = pd.DataFrame(fold_results)
    selection_df = pd.DataFrame(selection_results)
    predictions_df = pd.concat(
        out_of_fold_predictions,
        ignore_index=True,
    )

    # Every independent bearing should appear exactly once.
    if predictions_df["bearing_id"].nunique() != len(bearing_table):
        raise AssertionError(
            "Not every bearing appears exactly once in outer predictions."
        )

    if predictions_df["bearing_id"].duplicated().any():
        raise AssertionError(
            "A bearing appears in more than one outer test fold."
        )

    pooled_metrics = evaluate_predictions(predictions_df)

    fold_df.to_csv(OUTPUT_DIR / "outer_fold_metrics.csv", index=False)
    selection_df.to_csv(OUTPUT_DIR / "inner_selection_metrics.csv", index=False)
    predictions_df.to_csv(
        OUTPUT_DIR / "out_of_fold_predictions.csv",
        index=False,
    )

    summary = {
        "experiment": "Nested One-Class SVM validation",
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "candidate_nu_values": NU_VALUES,
        "features": FEATURES,
        "selection_metric": "Mean inner balanced accuracy",
        "tie_breaker": "Mean inner ROC-AUC, then smaller nu",
        "outer_fold_mean_metrics": {
            column: float(fold_df[column].mean())
            for column in [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
            ]
        },
        "pooled_out_of_fold_metrics": pooled_metrics,
        "selected_nu_by_outer_fold": {
            str(row["outer_fold"]): float(row["selected_nu"])
            for row in fold_results
        },
        "limitations": [
            "Only six independent healthy bearings are available.",
            "Outer test folds contain relatively few bearings.",
            "Inner hyperparameter selection uses labelled validation bearings.",
            "Results are specific to this dataset and evaluation design.",
        ],
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nOUTER FOLD RESULTS")
    print("=" * 70)
    print(fold_df.round(4).to_string(index=False))

    print("\nPOOLED OUT-OF-FOLD RESULTS")
    print("=" * 70)
    for name, value in pooled_metrics.items():
        print(f"{name}: {value}")

    print("\nSELECTED NU BY OUTER FOLD")
    print(fold_df[["outer_fold", "selected_nu"]].to_string(index=False))

    print("\nAll 32 bearings evaluated exactly once.")
    print("Saved results to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
