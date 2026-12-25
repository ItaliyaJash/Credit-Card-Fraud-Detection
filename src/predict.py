"""Load the selected fraud model and score new transaction rows.

Run from the project root after preprocessing.py, train.py and evaluate.py:
    python src/predict.py --input path/to/new_transactions.csv

The input CSV must contain Time, V1..V28 and Amount. A Class column is not required.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "predictions.csv"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_selected_artifacts(models_dir: Path = MODELS_DIR) -> tuple[Any, dict[str, Any]]:
    """Load the selected estimator and its threshold/feature configuration."""
    model_path = models_dir / "selected_model.joblib"
    config_path = models_dir / "selected_model_config.json"
    missing = [str(path) for path in (model_path, config_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Selected model artifacts are missing. Run `python src/evaluate.py` first:\n"
            + "\n".join(missing)
        )

    model = joblib.load(model_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required_config = {"selected_model", "threshold", "feature_columns"}
    absent = required_config - set(config)
    if absent:
        raise ValueError(f"Selected model configuration is missing keys: {sorted(absent)}")
    return model, config


def score_dataframe(
    transactions: pd.DataFrame,
    model: Any | None = None,
    config: dict[str, Any] | None = None,
    models_dir: Path = MODELS_DIR,
) -> pd.DataFrame:
    """Return a copy of the input with model score and fraud/genuine prediction columns."""
    if model is None or config is None:
        loaded_model, loaded_config = load_selected_artifacts(models_dir)
        model = loaded_model if model is None else model
        config = loaded_config if config is None else config

    feature_columns = config["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in transactions.columns]
    if missing_columns:
        raise ValueError(f"Input is missing required transaction features: {missing_columns}")

    X = transactions[feature_columns].copy()
    for column in feature_columns:
        X[column] = pd.to_numeric(X[column], errors="raise")
    if X.isna().any().any():
        raise ValueError("Input transaction features contain missing values.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Input transaction features contain infinite or non-finite values.")

    model_name = config["selected_model"]
    if model_name == "isolation_forest":
        scores = -np.asarray(model.decision_function(X), dtype=float)
    elif hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError("Selected model does not contain fraud class 1.")
        scores = np.asarray(probabilities[:, classes.index(1)], dtype=float)
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
    else:
        raise TypeError("Selected model does not expose a supported scoring method.")

    threshold = float(config["threshold"])
    prediction_codes = (scores >= threshold).astype(int)

    result = transactions.copy()
    result["risk_score"] = scores
    result["prediction"] = prediction_codes
    result["prediction_label"] = np.where(
        prediction_codes == 1, "Fraud - review", "Genuine - lower risk"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Score new credit-card transactions with the selected model.")
    parser.add_argument("--input", type=Path, required=True, help="CSV containing transaction feature columns")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Destination CSV for predictions")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    transactions = pd.read_csv(args.input)
    model, config = load_selected_artifacts(args.models_dir)
    predictions = score_dataframe(transactions, model, config, args.models_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    flagged = int((predictions["prediction"] == 1).sum())
    logger.info("Scored %s transactions; %s flagged for fraud review.", f"{len(predictions):,}", f"{flagged:,}")
    logger.info("Saved predictions to %s", args.output)
    logger.info("Score meaning: %s", config.get("score_semantics", "model score"))


if __name__ == "__main__":
    main()
