"""
preprocess.py
-------------
Column-agnostic text cleaning and dataset preparation.
Works with any company CSV — no hardcoded column names.
"""

import re
import pandas as pd
from pathlib import Path

MIN_COMPLAINT_LEN = 20


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"x{2,}", " ", text)       # remove XXXX redactions
    text = re.sub(r"[^a-z\s]", " ", text)    # letters + spaces only
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_prepare(
    csv_path: str,
    text_col: str,
    label_col: str,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Load any company complaints CSV and prepare it for training.

    Parameters
    ----------
    csv_path  : Path to CSV file
    text_col  : Column containing complaint text
    label_col : Column containing department / root cause label
    top_n     : Keep only top-N most frequent label classes
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print(f"[preprocess] Loading {path.name} ...")
    df = pd.read_csv(path, low_memory=False)

    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found. Available: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Available: {list(df.columns)}")

    df = df[[text_col, label_col]].copy()
    df.columns = ["raw_text", "label"]

    df.dropna(subset=["raw_text", "label"], inplace=True)
    df = df[df["raw_text"].str.strip().str.len() >= MIN_COMPLAINT_LEN]

    top_labels = df["label"].value_counts().nlargest(top_n).index.tolist()
    df = df[df["label"].isin(top_labels)].copy()

    print(f"[preprocess] Cleaning {len(df):,} rows ...")
    df["cleaned_text"] = df["raw_text"].apply(clean_text)
    df = df[df["cleaned_text"].str.len() >= MIN_COMPLAINT_LEN]

    print(f"[preprocess] Ready — {len(df):,} rows, {df['label'].nunique()} departments")
    print(f"[preprocess] Departments: {sorted(df['label'].unique().tolist())}")
    return df[["raw_text", "cleaned_text", "label"]].reset_index(drop=True)


def load_dataframe(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Same as load_and_prepare but accepts an already-loaded DataFrame.
    Used by the API onboarding route.
    """
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found. Available: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Available: {list(df.columns)}")

    df = df[[text_col, label_col]].copy()
    df.columns = ["raw_text", "label"]

    df.dropna(subset=["raw_text", "label"], inplace=True)
    df = df[df["raw_text"].str.strip().str.len() >= MIN_COMPLAINT_LEN]

    top_labels = df["label"].value_counts().nlargest(top_n).index.tolist()
    df = df[df["label"].isin(top_labels)].copy()

    df["cleaned_text"] = df["raw_text"].apply(clean_text)
    df = df[df["cleaned_text"].str.len() >= MIN_COMPLAINT_LEN]

    print(f"[preprocess] Ready — {len(df):,} rows, {df['label'].nunique()} departments")
    return df[["raw_text", "cleaned_text", "label"]].reset_index(drop=True)


def clean_single(text: str) -> str:
    return clean_text(text)