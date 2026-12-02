"""Reproduce the LIAR credit-history leakage evidence and show the correction removes it.
Writes results/leakage_check.txt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from fcc.config import HISTORY_COLS, HISTCOL_LABEL, LABEL_HISTCOL, LABELS, ROOT
from fcc.data import HIST_PREFIX, correct_history, load_split


def argmax_rule(df, prefix=""):
    """Trivial 'classifier': all-zero history -> 'true', else the label of the largest bucket."""
    cols = [prefix + c for c in HISTORY_COLS]
    m = df[cols].to_numpy()
    pred = np.where(m.sum(1) == 0, "true",
                    np.array([HISTCOL_LABEL[c] for c in HISTORY_COLS])[m.argmax(1)])
    return (pred == df["label"].to_numpy()).mean()


def main():
    lines = []
    p = lambda s="": (print(s), lines.append(s))
    splits = {s: load_split(s) for s in ("train", "valid", "test")}
    allrows = pd.concat(splits.values())
    n_by_speaker = allrows["speaker"].value_counts()
    p("LIAR credit-history leakage check")
    p("=" * 60)
    for name, df in splits.items():
        df = correct_history(df)
        raw = df[HISTORY_COLS].to_numpy()
        total = raw.sum(1)
        nt = df[df["label"] != "true"]
        own = np.array([r[LABEL_HISTCOL[l]] for _, r in nt.iterrows() for l in [r["label"]]])
        p(f"\n[{name}] rows={len(df)}")
        p(f"  non-'true' rows whose OWN-label bucket >= 1: {(own >= 1).sum()}/{len(nt)} "
          f"({(own >= 1).mean():.1%})")
        single = df[df["speaker"].map(n_by_speaker) == 1]
        s_nt = single[single["label"] != "true"]
        exact = sum(r[LABEL_HISTCOL[r["label"]]] == 1 and r[HISTORY_COLS].sum() == 1
                    for _, r in s_nt.iterrows())
        p(f"  single-statement speakers (appear once across all splits), non-'true': "
          f"history == exactly 1 in own bucket and 0 elsewhere: {exact}/{len(s_nt)}")
        s_t = single[single["label"] == "true"]
        p(f"  single-statement speakers, 'true': all-zero history: "
          f"{(s_t[HISTORY_COLS].sum(axis=1) == 0).sum()}/{len(s_t)}")
        zero = df[total == 0]
        p(f"  rows with all-zero RAW history: {len(zero)}; label distribution: "
          f"{zero['label'].value_counts().reindex(LABELS, fill_value=0).to_dict()}")
        zc = df[df[HIST_PREFIX + "total"] == 0]
        p(f"  rows with all-zero CORRECTED history: {len(zc)}; label distribution: "
          f"{zc['label'].value_counts().reindex(LABELS, fill_value=0).to_dict()}")
        p(f"  trivial history rule 6-way accuracy: RAW {argmax_rule(df):.1%}  vs  "
          f"CORRECTED {argmax_rule(df, HIST_PREFIX):.1%}  (chance ~{1/6:.1%})")
    p("\nConclusion: raw counts include the statement's own label (leak). All agents and baselines")
    p("see only corrected counts = raw minus 1 in the row's own-label bucket (no-op for 'true').")
    out = ROOT / "results" / "leakage_check.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
