"""Skepticism check (free, existing preds): is the courtroom more FALSE-leaning than B1 on the binary scale,
or does it only avoid the extreme labels?

    python audit/skepticism.py     # writes audit/skepticism_table.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import CONDS, LABELS, TRUE_PRIMARY  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ids = pd.read_csv(ROOT / "results/preds_F_full.csv", dtype=str)["id"].tolist()
    P = {c: pd.read_csv(ROOT / f"results/preds_{c}.csv", dtype={"id": str, "gold": str, "pred": str})
         .set_index("id").loc[ids] for c in CONDS}
    rows = ["| Condition | predicted binary FALSE | mean p_true | gold-TRUE → predicted TRUE | "
            "gold-FALSE → predicted FALSE | extremes (pants-fire + true) | "
            + " | ".join(LABELS) + " |",
            "|---|---|---|---|---|---|" + "---|" * len(LABELS)]
    for c in CONDS:
        d = P[c]
        pt = d["pred"].isin(TRUE_PRIMARY)
        gt = d["gold"].isin(TRUE_PRIMARY)
        mp = pd.to_numeric(d["p_true"], errors="coerce")
        cnt = d["pred"].value_counts().reindex(LABELS, fill_value=0)
        rows.append(f"| {c} | {(~pt).mean():.1%} | {'n/a' if mp.isna().all() else f'{mp.mean():.3f}'} | "
                    f"{pt[gt].mean():.1%} | {(~pt[~gt]).mean():.1%} | {(cnt['pants-fire'] + cnt['true']) / 300:.1%} | "
                    + " | ".join(str(int(x)) for x in cnt.values) + " |")
    rows.append("\nGold: 50% binary TRUE (150/300); 50 per label. p_true = P(half-true or better); "
                "P_memorization outputs no p_true.\n")

    # paired: does F say FALSE where B1 says TRUE more often than the reverse?
    out = ["| Paired comparison (binary prediction) | F says FALSE, other TRUE | F says TRUE, other FALSE | exact two-sided p |",
           "|---|---|---|---|"]
    fF = ~P["F_full"]["pred"].isin(TRUE_PRIMARY)
    for other in ("B1_single_meta", "B2_vote_meta_kmatched", "B0_single", "A1_no_context", "A2_no_rebuttal"):
        fO = ~P[other]["pred"].isin(TRUE_PRIMARY)
        a, b = int((fF & ~fO).sum()), int((~fF & fO).sum())
        out.append(f"| F_full vs {other} | {a} | {b} | {binomtest(a, a + b, 0.5).pvalue:.3f} |")
    pF = pd.to_numeric(P["F_full"]["p_true"])
    pB = pd.to_numeric(P["B1_single_meta"]["p_true"])
    diff = (pF - pB).to_numpy()
    rng = np.random.default_rng(0)
    bs = np.array([diff[rng.integers(0, 300, 300)].mean() for _ in range(10_000)])
    out.append(f"\nMean binary p_true, F_full − B1: {diff.mean():+.3f} "
               f"(95% bootstrap CI {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})")
    text = "\n".join(rows + out)
    (ROOT / "audit/skepticism_table.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
