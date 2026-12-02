"""Prompt-development diagnostics on a VALID-split run (never use on the test sample).

  python scripts/run.py --sample data/valid_30.csv --conditions FULL,B1 --run-name dev_v0
  python scripts/dev_check.py --run-name dev_v0
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fcc.config import LABEL2IDX, LABELS, binary
from fcc.paths import run_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args()
    raw = run_dirs(a.run_name)[0] / "raw"
    full = [json.loads(l) for l in open(raw / "FULL.jsonl", encoding="utf-8")]
    g = [r["gold"] for r in full]
    gb = np.array([binary(x) for x in g])

    def report(name, preds):
        acc6 = np.mean([p == x for p, x in zip(preds, g)])
        acc2 = np.mean([binary(p) == b for p, b in zip(preds, gb)])
        mae = np.mean([abs(LABEL2IDX[p] - LABEL2IDX[x]) for p, x in zip(preds, g)])
        dist = Counter(preds)
        print(f"{name:12s} acc6={acc6:.3f} acc2={acc2:.3f} MAE={mae:.2f} "
              f"pred dist={[dist.get(l, 0) for l in LABELS]}")

    report("judge_pre", [r["outputs"]["judge_pre"]["label"] for r in full])
    report("judge_post", [r["outputs"]["judge_post"]["label"] for r in full])
    if (raw / "B1.jsonl").exists():
        b1 = {json.loads(l)["id"]: json.loads(l)["pred"] for l in open(raw / "B1.jsonl")}
        report("B1", [b1[r["id"]] for r in full])
    print(f"gold dist={[Counter(g).get(l, 0) for l in LABELS]}")
    pp = np.array([r["outputs"]["prosecutor"]["p_true"] for r in full])
    pd_ = np.array([r["outputs"]["defender"]["p_true"] for r in full])
    jp = np.array([r["outputs"]["judge_post"]["p_true"] for r in full])
    for n, v in (("prosecutor", pp), ("defender", pd_), ("judge", jp)):
        print(f"{n:10s} p_true mean={v.mean():.2f} sd={v.std():.2f} | gold TRUE {v[gb == 1].mean():.2f} "
              f"vs FALSE {v[gb == 0].mean():.2f} | binary acc {np.mean((v > 0.5) == gb):.2f}")
    print(f"mean |P-D| gap={np.abs(pp - pd_).mean():.2f}; corr(P,D)={np.corrcoef(pp, pd_)[0, 1]:.2f}")
    print(f"skip rate={np.mean([r['skip'] for r in full]):.2f}; confidences P/D: "
          f"{Counter(r['outputs']['prosecutor']['confidence'] for r in full)} / "
          f"{Counter(r['outputs']['defender']['confidence'] for r in full)}")
    print(f"judge sided: {Counter(r['outputs']['judge_post']['more_convincing'] for r in full)}")


if __name__ == "__main__":
    main()
