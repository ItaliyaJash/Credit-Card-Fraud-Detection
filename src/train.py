"""Train fraud-detection models from the chronological CSV splits.

Run from the project root after preprocessing.py:
    python src/train.py

Optional lighter run:
    python src/train.py --skip-xgboost --skip-smote --skip-isolation-forest

The saved filenames are compatible with evaluate.py and the project notebooks.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_training_data(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Load training features/labels and validate their schema."""
    x_path = processed_dir / "X_train.csv"
    y_path = processed_dir / "y_train.csv"
    missing = [str(path) for path in (x_path, y_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Training split files are missing. Run `python src/preprocessing.py` first:\n"
            + "\n".join(missing)
        )

    X_train = pd.read_csv(x_path)
    y_frame = pd.read_csv(y_path)
    if "Class" not in y_frame.columns:
        raise ValueError("y_train.csv must contain a 'Class' column.")
    y_train = y_frame["Class"].astype("int64")

    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train contain different numbers of rows.")
    if X_train.empty:
        raise ValueError("Training data is empty.")
    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training data must contain both Class 0 and Class 1 examples.")
    if X_train.isna().any().any():
        raise ValueError("Training features contain missing values. Handle them before training.")

    return X_train, y_train


def save_model(model: Any, name: str, models_dir: Path) -> Path:
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path)
    logger.info("Saved %s", path)
    return path


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models_dir: Path = MODELS_DIR,
    run_xgboost: bool = True,
    run_smote: bool = True,
    run_isolation_forest: bool = True,
    rf_estimators: int = 200,
    xgb_estimators: int = 300,
    isolation_estimators: int = 150,
) -> dict[str, Any]:
    """Fit baseline and candidate models; return the fitted estimators."""
    models_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = X_train.columns.tolist()
    models: dict[str, Any] = {}

    # 1. Majority-class baseline. This demonstrates why accuracy alone is misleading.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    models["dummy_classifier"] = dummy
    save_model(dummy, "dummy_classifier", models_dir)

    # 2. Logistic Regression with training-only standardization and class weighting.
    logistic = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )),
    ])
    logistic.fit(X_train, y_train)
    models["logistic_regression"] = logistic
    save_model(logistic, "logistic_regression", models_dir)

    # 3. Random Forest with balanced bootstrap sample weights.
    random_forest = RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_forest.fit(X_train, y_train)
    models["random_forest"] = random_forest
    save_model(random_forest, "random_forest", models_dir)

    # 4. XGBoost is optional so the core workflow can run without that package.
    if run_xgboost:
        try:
            from xgboost import XGBClassifier
        except ImportError:
            logger.warning("xgboost is not installed; skipping XGBoost. Install with `pip install xgboost`.")
        else:
            negative_count = int((y_train == 0).sum())
            positive_count = int((y_train == 1).sum())
            if positive_count == 0:
                raise ValueError("Training split has no fraud examples; cannot calculate scale_pos_weight.")
            scale_pos_weight = negative_count / positive_count
            logger.info("XGBoost scale_pos_weight: %.2f", scale_pos_weight)
            xgb_model = XGBClassifier(
                n_estimators=xgb_estimators,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                objective="binary:logistic",
                eval_metric="aucpr",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            xgb_model.fit(X_train, y_train, verbose=False)
            models["xgboost"] = xgb_model
            save_model(xgb_model, "xgboost", models_dir)

    # 5. SMOTE is applied only inside the training pipeline, never to validation/test.
    if run_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
        except ImportError:
            logger.warning("imbalanced-learn is not installed; skipping SMOTE. Install with `pip install imbalanced-learn`.")
        else:
            smote_model = ImbPipeline(steps=[
                ("scaler", StandardScaler()),
                ("smote", SMOTE(
                    sampling_strategy=0.10,
                    random_state=RANDOM_STATE,
                    k_neighbors=5,
                )),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                )),
            ])
            smote_model.fit(X_train, y_train)
            models["logistic_regression_smote"] = smote_model
            save_model(smote_model, "logistic_regression_smote", models_dir)

    # 6. Fit Isolation Forest on genuine transactions only.
    if run_isolation_forest:
        normal_rows = X_train.loc[y_train == 0]
        isolation_model = IsolationForest(
            n_estimators=isolation_estimators,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        isolation_model.fit(normal_rows)
        models["isolation_forest"] = isolation_model
        save_model(isolation_model, "isolation_forest", models_dir)

    metadata = {
        "feature_columns": feature_columns,
        "target_column": "Class",
        "positive_class": 1,
        "negative_class": 0,
        "random_state": RANDOM_STATE,
        "training_rows": int(len(X_train)),
        "training_fraud_count": int(y_train.sum()),
        "models_saved": list(models.keys()),
        "score_semantics": {
            "isolation_forest": "anomaly_score; higher means more anomalous",
            "other_models": "positive_class_score; use as ranking score unless calibrated",
        },
    }
    metadata_path = models_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved training metadata to %s", metadata_path)
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credit-card fraud detection models.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--skip-xgboost", action="store_true")
    parser.add_argument("--skip-smote", action="store_true")
    parser.add_argument("--skip-isolation-forest", action="store_true")
    parser.add_argument("--rf-estimators", type=int, default=200)
    parser.add_argument("--xgb-estimators", type=int, default=300)
    parser.add_argument("--isolation-estimators", type=int, default=150)
    args = parser.parse_args()

    X_train, y_train = load_training_data(args.processed_dir)
    logger.info("Training rows: %s | fraud: %s", f"{len(X_train):,}", f"{int(y_train.sum()):,}")
    train_models(
        X_train,
        y_train,
        models_dir=args.models_dir,
        run_xgboost=not args.skip_xgboost,
        run_smote=not args.skip_smote,
        run_isolation_forest=not args.skip_isolation_forest,
        rf_estimators=args.rf_estimators,
        xgb_estimators=args.xgb_estimators,
        isolation_estimators=args.isolation_estimators,
    )
    logger.info("Training complete. Next run: python src/evaluate.py")


if __name__ == "__main__":
    main()
