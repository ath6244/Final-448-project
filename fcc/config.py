"""Shared constants: labels, mappings, prices, paths, temperatures."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
PROMPTS_DIR = ROOT / "prompts"
CACHE_DIR = ROOT / "cache"

LIAR_URL = "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/{split}.tsv"
COLUMNS = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
           "barely_true", "false", "half_true", "mostly_true", "pants_fire", "context"]

# Ordinal 0..5
LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}

# Primary binary mapping and the sensitivity variant (half-true -> FALSE)
BINARY_TRUE = {"half-true", "mostly-true", "true"}
BINARY_TRUE_SENS = {"mostly-true", "true"}

# Credit-history columns in LIAR and the label each one counts. There is no "true" bucket.
HISTORY_COLS = ["barely_true", "false", "half_true", "mostly_true", "pants_fire"]
HISTCOL_LABEL = {"barely_true": "barely-true", "false": "false", "half_true": "half-true",
                 "mostly_true": "mostly-true", "pants_fire": "pants-fire"}
LABEL_HISTCOL = {v: k for k, v in HISTCOL_LABEL.items()}

# USD per 1M tokens (input, output). Override with --price-in / --price-out.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "mock": (0.15, 0.60),
}
DEFAULT_MODEL = "gpt-4o-mini"

TEMP_AGENT = 0.3
TEMP_VOTE = 0.7
RETRY_SAMPLE_OFFSET = 1000  # sample_index offset used for the one JSON-repair retry

CONDITIONS = ["B0_single", "B1_single_meta", "B2_vote_meta_k5", "B2_vote_meta_kmatched",
              "F_full", "A1_no_context", "A2_no_rebuttal", "P_memorization"]


def binary(label: str, sensitivity: bool = False) -> int:
    """1 = TRUE side, 0 = FALSE side."""
    return int(label in (BINARY_TRUE_SENS if sensitivity else BINARY_TRUE))
