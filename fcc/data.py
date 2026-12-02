"""LIAR loading, leakage-corrected speaker history, sampling, metadata formatting."""
import csv

import pandas as pd

from .config import COLUMNS, DATA_RAW, HISTORY_COLS, LABEL_HISTCOL, LABELS

HIST_PREFIX = "hist_"  # corrected history columns; raw counts are never exposed to models


def load_split(split: str, raw_dir=DATA_RAW) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / f"{split}.tsv", sep="\t", header=None, quoting=csv.QUOTE_NONE,
                     dtype=str, keep_default_na=False)
    df.columns = COLUMNS
    df = df[df["label"].isin(LABELS)].reset_index(drop=True)
    for c in HISTORY_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df


def correct_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add hist_<col> = raw count minus 1 in the row's own-label bucket (no-op for 'true'), floored at 0."""
    out = df.copy()
    for c in HISTORY_COLS:
        own = out["label"].map(LABEL_HISTCOL).eq(c).astype(int)
        out[HIST_PREFIX + c] = (out[c] - own).clip(lower=0)
    out[HIST_PREFIX + "total"] = out[[HIST_PREFIX + c for c in HISTORY_COLS]].sum(axis=1)
    return out


def public_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw history counts so downstream code cannot accidentally show them to a model."""
    return df.drop(columns=HISTORY_COLS)


def make_sample(df: pd.DataFrame, n_per_class: int, seed: int = 42) -> pd.DataFrame:
    counts = df["label"].value_counts()
    short = {l: int(counts.get(l, 0)) for l in LABELS if counts.get(l, 0) < n_per_class}
    if short:
        raise ValueError(f"Not enough rows for n_per_class={n_per_class}: {short}")
    parts = [df[df["label"] == l].sample(n=n_per_class, random_state=seed) for l in LABELS]
    return pd.concat(parts).reset_index(drop=True)


def _v(x) -> str:
    x = str(x).strip()
    return x if x else "unknown"


def format_metadata(row) -> str:
    """The exact speaker-metadata block shown to the Context Analyst AND to B1/B2 (fairness)."""
    h = {c: int(row[HIST_PREFIX + c]) for c in HISTORY_COLS}
    hist = (f"pants-fire: {h['pants_fire']}, false: {h['false']}, barely-true: {h['barely_true']}, "
            f"half-true: {h['half_true']}, mostly-true: {h['mostly_true']}; "
            f"total: {int(row[HIST_PREFIX + 'total'])}")
    return (f"Speaker: {_v(row['speaker'])}\n"
            f"Speaker's job: {_v(row['job'])}\n"
            f"State: {_v(row['state'])}\n"
            f"Party: {_v(row['party'])}\n"
            f"Speaker's record on their OTHER PolitiFact-rated statements (this statement excluded; "
            f"'true' ratings are not counted in this record): {hist}")
