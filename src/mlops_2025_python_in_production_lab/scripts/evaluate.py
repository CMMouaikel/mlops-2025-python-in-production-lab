import argparse
import json
import os
import pickle
import pandas as pd
from sklearn.metrics import accuracy_score
from utils.file_utils import load_csv

# Must match the order used in train.py (FEATURE_ORDER)
FEATURE_ORDER = [
    "Pclass",      # index 0
    "Sex",         # index 1
    "Age",         # index 2
    "Fare",        # index 3
    "Embarked",    # index 4
    "Title",       # index 5
    "Family_size", # index 6
]
LABEL_COL = "Survived"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a saved Titanic model on a labeled features CSV.")
    p.add_argument("--input", required=True, help="Path to features CSV (must include Survived)")
    p.add_argument("--model", default="models/model.pkl", help="Path to pickled model")
    p.add_argument("--report", default=None, help="Optional path to write JSON metrics")
    return p


def select_Xy(df: pd.DataFrame):
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")
    if LABEL_COL not in df.columns:
        raise ValueError("Evaluation requires a 'Survived' column in the input file.")

    X = df[FEATURE_ORDER].copy()
    y = df[LABEL_COL].copy()
    return X, y


def main():
    args = build_parser().parse_args()

    df = load_csv(args.input)
    X, y = select_Xy(df)

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    y_pred = model.predict(X)
    acc = float(accuracy_score(y, y_pred))
    print(f"[evaluate] Accuracy: {acc:.4f} (n={len(y)})")

    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as fp:
            json.dump({"accuracy": acc, "n": int(len(y))}, fp, indent=2)
        print(f"[evaluate] Wrote report → {args.report}")


if __name__ == "__main__":
    main()
