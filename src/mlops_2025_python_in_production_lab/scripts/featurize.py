#!/usr/bin/env python
"""
featurize.py

Create a features matrix exactly as in the notebook (no new features).

Expected inputs (already produced by preprocess.py):
- Columns like: PassengerId (optional), Pclass, Sex, Age, Fare, Embarked, Title, Family_size
- 'Survived' may exist (train) or not (test)

Output:
- CSV with feature columns ready for train/eval.
- If 'Survived' exists, it is kept as the last column.

Notes:
- No encoding/scaling here (ColumnTransformer lives in train.py).
- No fitting in this step; we only select/reorder columns.
"""

import argparse
import pandas as pd
from utils.file_utils import load_csv, save_csv


# Feature columns used by the notebook/pipeline
FEATURE_COLS = [
    "Pclass",        # numeric
    "Sex",           # categorical
    "Age",           # numeric (already imputed/cast in preprocess)
    "Fare",          # numeric (filled in preprocess when needed)
    "Embarked",      # categorical
    "Title",         # categorical (extracted & normalized in preprocess)
    "Family_size",   # categorical bucket (Alone/Small/Large), created in preprocess
]

# Optional ID column (kept if present for traceability)
ID_COL = "PassengerId"

LABEL_COL = "Survived"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Featurize Titanic dataset (notebook-faithful, no new features)."
    )
    p.add_argument("--input", required=True, help="Path to preprocessed CSV")
    p.add_argument("--output", required=True, help="Path to write features CSV")
    # Optional: keep PassengerId in the output
    p.add_argument(
        "--keep-id", action="store_true", default=False,
        help=f"Keep '{ID_COL}' in the output if present."
    )
    return p


def featurize(df: pd.DataFrame, keep_id: bool = False) -> pd.DataFrame:
    df = df.copy()

    available_feats = [c for c in FEATURE_COLS if c in df.columns]

    cols = []
    if keep_id and ID_COL in df.columns:
        cols.append(ID_COL)

    cols += available_feats

    has_label = LABEL_COL in df.columns
    if has_label:
        cols_with_label = cols + [LABEL_COL]
    else:
        cols_with_label = cols

    cols_with_label = [c for c in cols_with_label if c in df.columns]

    Xy = df[cols_with_label].copy()

    return Xy


def main():
    args = build_parser().parse_args()
    df = load_csv(args.input)

    Xy = featurize(df, keep_id=args.keep_id)

    save_csv(Xy, args.output)

    has_label = LABEL_COL in Xy.columns
    kind = "TRAIN (with label)" if has_label else "TEST (no label)"
    print(f"[featurize] {kind} → {args.output}")
    print(f"[featurize] columns: {list(Xy.columns)}")
    print(f"[featurize] rows: {len(Xy)}")


if __name__ == "__main__":
    main()
