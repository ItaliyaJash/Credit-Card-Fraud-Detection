"""Compare trained models, select a threshold on validation data, and test once.

Run from the project root after preprocessing.py and train.py:
    python src/evaluate.py

Optional:
    python src/evaluate.py --model xgboost --target-recall 0.80

The selected model and threshold are saved for predict.py and app/main.py.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CANDIDATE_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "logistic_regression_smote",
    "isolation_forest",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_splits(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str]]:
    """Load validation and test partitions produced by preprocessing.py."""
    paths = [
        processed_dir / "X_valid.csv",
        processed_dir / "y_valid.csv",
        processed_dir / "X_test.csv",
        processed_dir / "y_test.csv",
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Validation/test splits are missing. Run `python src/preprocessing.py` first:\n"
            + "\n".join(missing)
        )

    X_valid = pd.read_csv(paths[0])
    y_valid_frame = pd.read_csv(paths[1])
    X_test = pd.read_csv(paths[2])
    y_test_frame = pd.read_csv(paths[3])
    if "Class" not in y_valid_frame or "Class" not in y_test_frame:
        raise ValueError("The y_valid.csv and y_test.csv files must contain a 'Class' column.")

    y_valid = y_valid_frame["Class"].astype("int64")
    y_test = y_test_frame["Class"].astype("int64")
    feature_columns = X_valid.columns.tolist()

    if X_valid.empty or X_test.empty:
        raise ValueError("Validation or test data is empty.")
    if X_test.columns.tolist() != feature_columns:
        raise ValueError("Validation and test feature columns do not match.")
    if len(X_valid) != len(y_valid) or len(X_test) != len(y_test):
        raise ValueError("Feature and target row counts do not match.")
    if y_valid.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Validation and test partitions must each contain both classes.")
    if X_valid.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Validation/test features contain missing values.")

    return X_valid, y_valid, X_test, y_test, feature_columns


def positive_class_scores(model_name: str, model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return scores where larger values indicate stronger evidence of fraud."""
    if model_name == "isolation_forest":
        return -np.asarray(model.decision_function(X), dtype=float)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError(f"Model {model_name} has no positive class (1).")
        positive_index = classes.index(1)
        return np.asarray(probabilities[:, positive_index], dtype=float)

    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)

    raise TypeError(f"Model {model_name} does not expose a supported scoring method.")


def choose_threshold(
    y_true: pd.Series,
    scores: np.ndarray,
    target_recall: float = 0.80,
) -> tuple[float, str, float, float, float]:
    """Choose a validation threshold: max precision at target recall, else max F1."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be greater than 0 and at most 1.")

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        raise ValueError("Could not derive a decision threshold from validation scores.")

    eligible = np.where(recall[:-1] >= target_recall)[0]
    if len(eligible):
        best_index = int(eligible[np.argmax(precision[:-1][eligible])])
        policy = "Best precision among thresholds meeting target recall"
    else:
        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-12)
        )
        best_index = int(np.argmax(f1_values))
        policy = "Target recall unavailable; selected validation F1 maximum"

    threshold = float(thresholds[best_index])
    predictions = (scores >= threshold).astype(int)
    p = float(precision_score(y_true, predictions, zero_division=0))
    r = float(recall_score(y_true, predictions, zero_division=0))
    f1 = float(f1_score(y_true, predictions, zero_division=0))
    return threshold, policy, p, r, f1


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def evaluate_models(
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    selected_model_name: str | None = None,
    target_recall: float = 0.80,
) -> dict[str, Any]:
    """Rank models on validation AP, tune one threshold, and evaluate on test once."""
    X_valid, y_valid, X_test, y_test, feature_columns = load_splits(processed_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    training_metadata_path = models_dir / "training_metadata.json"
    if training_metadata_path.exists():
        training_metadata = json.loads(training_metadata_path.read_text(encoding="utf-8"))
        expected_features = training_metadata.get("feature_columns")
        if expected_features and expected_features != feature_columns:
            raise ValueError("Feature columns differ from training metadata. Re-run preprocessing and training.")

    model_names = ["dummy_classifier"] + CANDIDATE_NAMES
    models: dict[str, Any] = {}
    for name in model_names:
        model_path = models_dir / f"{name}.joblib"
        if model_path.exists():
            models[name] = joblib.load(model_path)

    candidates = {name: model for name, model in models.items() if name != "dummy_classifier"}
    if not candidates:
        raise FileNotFoundError(
            f"No candidate model files found in {models_dir}. Run `python src/train.py` first."
        )

    validation_scores: dict[str, np.ndarray] = {}
    comparison_rows: list[dict[str, Any]] = []
    for name, model in models.items():
        scores = positive_class_scores(name, model, X_valid[feature_columns])
        validation_scores[name] = scores
        comparison_rows.append({
            "model": name,
            "average_precision": float(average_precision_score(y_valid, scores)),
            "roc_auc": float(roc_auc_score(y_valid, scores)),
        })

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "average_precision", ascending=False
    ).reset_index(drop=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(reports_dir / "validation_model_comparison.csv", index=False)

    if selected_model_name is None:
        # The dummy majority-class model is a baseline, not a deployable candidate.
        candidate_comparison = comparison[comparison["model"] != "dummy_classifier"]
        selected_model_name = str(candidate_comparison.iloc[0]["model"])
    if selected_model_name not in candidates:
        raise ValueError(
            f"Unknown/unavailable model '{selected_model_name}'. Available: {sorted(candidates)}"
        )

    selected_model = candidates[selected_model_name]
    selected_valid_scores = validation_scores[selected_model_name]
    threshold, policy, valid_precision, valid_recall, valid_f1 = choose_threshold(
        y_valid, selected_valid_scores, target_recall
    )

    # Plot validation precision-recall curves for all candidates.
    plt.figure(figsize=(9, 6))
    for name, scores in validation_scores.items():
        precision_curve, recall_curve, _ = precision_recall_curve(y_valid, scores)
        ap = average_precision_score(y_valid, scores)
        plt.plot(recall_curve, precision_curve, label=f"{name} (AP={ap:.4f})")
    plt.axhline(
        float(y_valid.mean()), linestyle="--", color="gray",
        label=f"Positive prevalence={float(y_valid.mean()):.4f}",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "validation_precision_recall_curves.png", dpi=160)
    plt.close()

    # Only now use the untouched test partition for final evaluation.
    test_scores = positive_class_scores(selected_model_name, selected_model, X_test[feature_columns])
    test_predictions = (test_scores >= threshold).astype(int)
    test_report = classification_report(
        y_test,
        test_predictions,
        target_names=["Genuine", "Fraud"],
        output_dict=True,
        zero_division=0,
    )
    test_metrics = {
        "selected_model": selected_model_name,
        "threshold": threshold,
        "threshold_policy": policy,
        "target_recall_goal": target_recall,
        "validation": {
            "average_precision": float(average_precision_score(y_valid, selected_valid_scores)),
            "roc_auc": float(roc_auc_score(y_valid, selected_valid_scores)),
            "precision_at_threshold": valid_precision,
            "recall_at_threshold": valid_recall,
            "f1_at_threshold": valid_f1,
        },
        "test": {
            "accuracy": float(accuracy_score(y_test, test_predictions)),
            "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
            "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
            "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
            "average_precision": float(average_precision_score(y_test, test_scores)),
            "roc_auc": float(roc_auc_score(y_test, test_scores)),
            "confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
            "classification_report": test_report,
            "test_rows": int(len(y_test)),
            "test_fraud_count": int(y_test.sum()),
        },
    }

    with (reports_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2, default=_json_default)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        display_labels=["Genuine", "Fraud"],
        cmap="Blues",
        values_format="d",
    )
    plt.title(f"Final Test Confusion Matrix — {selected_model_name}")
    plt.tight_layout()
    plt.savefig(figures_dir / "test_confusion_matrix.png", dpi=160)
    plt.close()

    # Save the exact selected estimator and decision policy for inference.
    joblib.dump(selected_model, models_dir / "selected_model.joblib")
    config = {
        "selected_model": selected_model_name,
        "threshold": threshold,
        "feature_columns": feature_columns,
        "target_recall_goal": target_recall,
        "threshold_selection": policy,
        "score_semantics": (
            "anomaly_score; higher means more anomalous"
            if selected_model_name == "isolation_forest"
            else "positive_class_score; interpret as a ranking score unless calibrated"
        ),
    }
    (models_dir / "selected_model_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    logger.info("Validation model comparison:\n%s", comparison.to_string(index=False))
    logger.info("Selected model: %s", selected_model_name)
    logger.info("Selected threshold: %.8f (%s)", threshold, policy)
    logger.info(
        "Test — precision: %.4f | recall: %.4f | F1: %.4f | AP: %.4f | ROC-AUC: %.4f",
        test_metrics["test"]["precision"],
        test_metrics["test"]["recall"],
        test_metrics["test"]["f1"],
        test_metrics["test"]["average_precision"],
        test_metrics["test"]["roc_auc"],
    )
    logger.info("Saved selected model/config to %s", models_dir)
    logger.info("Saved reports and figures to %s", reports_dir)
    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fraud models and select a decision threshold.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--model", type=str, default=None, help="Optional model name to evaluate/select")
    parser.add_argument("--target-recall", type=float, default=0.80)
    args = parser.parse_args()

    evaluate_models(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        selected_model_name=args.model,
        target_recall=args.target_recall,
    )


if __name__ == "__main__":
    main()
