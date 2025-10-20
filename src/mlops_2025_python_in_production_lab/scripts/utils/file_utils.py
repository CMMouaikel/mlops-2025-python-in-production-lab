import os
import sys
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """Safely load a CSV file into a pandas DataFrame."""
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        print(f"[ERROR] File not found: {path}", file=sys.stderr)
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print(f"[ERROR] File is empty: {path}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"[ERROR] Failed to read {path}: {e}", file=sys.stderr)
        sys.exit(3)


def save_csv(df: pd.DataFrame, path: str):
    """Safely save a pandas DataFrame to CSV."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[INFO] Saved file → {path}")
    except Exception as e:
        print(f"[ERROR] Failed to save {path}: {e}", file=sys.stderr)
        sys.exit(4)
