#!/usr/bin/env python
"""
predict.py

Use the trained Titanic model to generate survival predictions.

Input:
  - CSV from featurize.py (test features, no Survived column)
  - Pickled pipeline from train.py (includes bins + encoders + classifier)

Output:
  - CSV containing PassengerId (if present) and predicted Survived values.

Usage:
  python predict.py \
    --input data/processed/test_features.csv \
    --model models/model.pkl \
    --output reports/predictions.csv
"""

import argparse
import os
import pickle
import pandas as pd
from utils.file_utils import load_csv, save_csv

FEATURE_ORDER = [
    "Pclass", "Sex", "Age", "Fare", "Embarked", "Title", "Family_size"
]
OPTIONAL_ID = "PassengerId"
LABEL_COL = "Survived"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate predictions using a trained Titanic model.")
    p.add_argument("--input", required=True, help="Path to features CSV (from featurize.py)")
    p.add_argument("--model", default="models/model.pkl", help="Path to trained model (pickle)")
    p.add_argument("--output", default="reports/predictions.csv", help="Path to write predictions CSV")
    return p


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Selects features in the same order used for training."""
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")
    X = df[FEATURE_ORDER].copy()
    return X


def main():
    args = build_parser().parse_args()

    df = load_csv(args.input)
    if LABEL_COL in df.columns:
        df = df.drop(columns=[LABEL_COL])

    X = select_features(df)

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    preds = model.predict(X)

    out = pd.DataFrame({
        OPTIONAL_ID: df[OPTIONAL_ID] if OPTIONAL_ID in df.columns else range(len(preds)),
        "Survived": preds
    })

    save_csv(out, args.output)
    print(f"[predict] Generated predictions → {args.output}")
    print(out.head())


if __name__ == "__main__":
    main()
