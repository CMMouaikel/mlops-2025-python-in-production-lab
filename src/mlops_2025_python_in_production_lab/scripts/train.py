import argparse
import os
import pickle
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, KBinsDiscretizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from mlops_2025_python_in_production_lab.utils.file_utils import load_csv

# The exact feature order expected by the notebook’s index-based transformers:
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
OPTIONAL_ID = "PassengerId"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train baseline Logistic Regression on Titanic features.")
    p.add_argument("--input", required=True, help="Path to features CSV (from featurize.py)")
    p.add_argument("--output", default="models/model.pkl", help="Path to save pickled model")
    p.add_argument("--test-size", type=float, default=0.2, help="Test size fraction (default: 0.2)")
    p.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    return p


def make_pipeline() -> Pipeline:
    bins = ColumnTransformer(
        [('Kbins', KBinsDiscretizer(n_bins=15, encode='ordinal', strategy='quantile'), [0, 2])],
        remainder='passthrough'
    )

    num_cat_transformation = ColumnTransformer([
        ('scaling', MinMaxScaler(), [0, 2]),
        ('onehotencolding1', OneHotEncoder(), [1, 3]),
        ('ordinal', OrdinalEncoder(), [4]),
        ('onehotencolding2', OneHotEncoder(), [5, 6]),
    ], remainder='passthrough')

    pipe = Pipeline([
        ('bins', bins),
        ('num_cat_transformation', num_cat_transformation),
        ('classifier', LogisticRegression(max_iter=200))
    ])
    return pipe


def select_Xy(df: pd.DataFrame):
    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")

    X = df[FEATURE_ORDER].copy()
    y = None
    if LABEL_COL in df.columns:
        y = df[LABEL_COL].copy()

    return X, y


def main():
    args = build_parser().parse_args()

    # Load features
    df = load_csv(args.input)

    X, y = select_Xy(df)

    if y is None:
        raise ValueError("Training requires a 'Survived' column in the input features file.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[train] Held-out accuracy: {acc:.4f} (n={len(y_test)})")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    print("saving")
    with open(args.output, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[train] Saved model → {args.output}")


if __name__ == "__main__":
    main()
