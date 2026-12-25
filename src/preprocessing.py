"""Load the Kaggle credit-card dataset and create chronological data splits.

Run from the project root:
    python src/preprocessing.py

Expected input:
    data/raw/creditcard.csv

Outputs (consumed by train.py and evaluate.py):
    data/processed/X_train.csv, y_train.csv
    data/processed/X_valid.csv, y_valid.csv
    data/processed/X_test.csv, y_test.csv
    data/processed/split_metadata.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_dataset(data_path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, int]:
    """Load and validate the Kaggle CSV. Exact duplicate rows are reported, not dropped."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it in data/raw/creditcard.csv."
        )

    df = pd.read_csv(data_path)
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Keep only the documented dataset columns, in a deterministic order.
    df = df[EXPECTED_COLUMNS].copy()

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'Class' contains missing values.")

    labels = set(pd.to_numeric(df[TARGET_COLUMN], errors="raise").unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary Class labels 0 and 1; found {sorted(labels)}")

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype("int64")

    if df[FEATURE_COLUMNS].isna().any().any():
        missing = df[FEATURE_COLUMNS].isna().sum()
        missing = missing[missing > 0].to_dict()
        raise ValueError(f"Feature columns contain missing values: {missing}")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Feature columns contain infinite or non-finite values.")

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        logger.warning(
            "Found %s exact duplicate rows. They are being retained; review them "
            "before deciding whether removal is appropriate.",
            f"{duplicate_count:,}",
        )

    return df, duplicate_count


def _split_summary(name: str, X_part: pd.DataFrame, y_part: pd.Series) -> dict[str, Any]:
    return {
        "split": name,
        "rows": int(len(X_part)),
        "fraud_count": int(y_part.sum()),
        "fraud_percent": float(y_part.mean() * 100) if len(y_part) else 0.0,
        "min_time": float(X_part["Time"].min()) if len(X_part) else None,
        "max_time": float(X_part["Time"].max()) if len(X_part) else None,
    }


def create_splits(
    df: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Sort by Time, then create chronological train/validation/test partitions."""
    total_fraction = train_fraction + validation_fraction + test_fraction
    if any(value <= 0 or value >= 1 for value in (train_fraction, validation_fraction, test_fraction)):
        raise ValueError("Each split fraction must be greater than 0 and less than 1.")
    if abs(total_fraction - 1.0) > 1e-9:
        raise ValueError("Train, validation and test fractions must sum to 1.0.")

    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    X = ordered[FEATURE_COLUMNS].copy()
    y = ordered[TARGET_COLUMN].astype("int64").copy()

    n_rows = len(ordered)
    train_end = int(n_rows * train_fraction)
    validation_end = int(n_rows * (train_fraction + validation_fraction))

    splits = {
        "train": (X.iloc[:train_end].copy(), y.iloc[:train_end].copy()),
        "valid": (X.iloc[train_end:validation_end].copy(), y.iloc[train_end:validation_end].copy()),
        "test": (X.iloc[validation_end:].copy(), y.iloc[validation_end:].copy()),
    }

    for split_name, (X_part, y_part) in splits.items():
        if X_part.empty:
            raise ValueError(f"The {split_name} split is empty. Adjust split fractions.")
        if int(y_part.sum()) == 0:
            raise ValueError(
                f"The {split_name} split contains no fraud examples. "
                "Review the chronological split strategy."
            )

    # Confirm that no later time period is used to train an earlier one.
    X_train, _ = splits["train"]
    X_valid, _ = splits["valid"]
    X_test, _ = splits["test"]
    if X_train["Time"].max() > X_valid["Time"].min():
        raise AssertionError("Training and validation time ranges overlap.")
    if X_valid["Time"].max() > X_test["Time"].min():
        raise AssertionError("Validation and test time ranges overlap.")

    return splits


def save_splits(
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    output_dir: Path = PROCESSED_DIR,
    duplicate_count: int = 0,
    fractions: dict[str, float] | None = None,
) -> Path:
    """Save split CSVs and metadata using the filenames expected by the other modules."""
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for split_name in ("train", "valid", "test"):
        X_part, y_part = splits[split_name]
        X_part.to_csv(output_dir / f"X_{split_name}.csv", index=False)
        y_part.to_frame(TARGET_COLUMN).to_csv(
            output_dir / f"y_{split_name}.csv", index=False
        )
        summaries.append(_split_summary(split_name, X_part, y_part))

    metadata = {
        "dataset": "Kaggle mlg-ulb/creditcardfraud",
        "split_strategy": "chronological_after_sorting_by_Time",
        "fractions": fractions or {"train": 0.70, "validation": 0.15, "test": 0.15},
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "duplicate_rows_reported_and_retained": int(duplicate_count),
        "splits": summaries,
        "fraud_counts": {
            "train": int(splits["train"][1].sum()),
            "validation": int(splits["valid"][1].sum()),
            "test": int(splits["test"][1].sum()),
        },
    }

    metadata_path = output_dir / "split_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create chronological fraud-detection data splits.")
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH, help="Path to creditcard.csv")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR, help="Directory for split CSVs")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    df, duplicate_count = load_dataset(args.data)
    logger.info("Loaded dataset: %s rows, %s columns", f"{len(df):,}", len(df.columns))
    logger.info("Class counts:\n%s", df[TARGET_COLUMN].value_counts().sort_index().to_string())

    fractions = {
        "train": args.train_fraction,
        "validation": args.validation_fraction,
        "test": args.test_fraction,
    }
    splits = create_splits(df, **{
        "train_fraction": args.train_fraction,
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
    })
    metadata_path = save_splits(splits, args.output_dir, duplicate_count, fractions)

    for name, (X_part, y_part) in splits.items():
        logger.info(
            "%s: %s rows | fraud: %s (%.4f%%) | Time: %.0f to %.0f",
            name,
            f"{len(X_part):,}",
            f"{int(y_part.sum()):,}",
            float(y_part.mean() * 100),
            float(X_part["Time"].min()),
            float(X_part["Time"].max()),
        )
    logger.info("Saved split files and metadata to %s", args.output_dir)
    logger.info("Metadata: %s", metadata_path)


if __name__ == "__main__":
    main()
