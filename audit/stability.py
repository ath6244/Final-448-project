"""Audit part D: run-to-run stability. Re-runs B1, B2 (k=12) and F_full on the same 300 statements into a
SEPARATE cache file per replicate, so identical prompts get fresh samples and the main cache/results are
untouched.

    python audit/stability.py --replicate 1 --max-usd 2   # -> cache/stability_r1.sqlite, audit/stability/r1/
    python audit/stability.py --replicate 2 --max-usd 2
    python audit/stability.py --report                    # table for main run + replicates
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audit"))

import numpy as np
import pandas as pd

OUT = ROOT / "audit" / "stability"
K = 12


async def replicate(n, max_usd):
    from tqdm import tqdm

    from fcc.llm import LLMClient
    from fcc.pipeline import full_accounting, run_full, run_single, run_vote_samples
    cache = ROOT / "cache" / f"stability_r{n}.sqlite"
    client = LLMClient(model="gpt-4o-mini", concurrency=8, max_usd=max_usd, cache_path=cache)
    rows = pd.read_csv(ROOT / "data/sample_300.csv", dtype=str, keep_default_na=False).to_dict("records")
    out = OUT / f"r{n}"
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"B1": lambda r: run_single(client, r, True), "B2": lambda r: run_vote_samples(client, r, K),
            "FULL": lambda r: run_full(client, r, True)}
    for name, fn in jobs.items():
        recs = []
        for f in tqdm(asyncio.as_completed([fn(r) for r in rows]), total=len(rows), desc=f"r{n} {name}", ncols=80):
            recs.append(await f)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    f_tok = np.mean([(lambda a: a["in_tok"] + a["out_tok"])(full_accounting(json.loads(l), "post"))
                     for l in open(out / "FULL.jsonl", encoding="utf-8")])
    print(f"replicate {n}: fresh calls {client.n_fresh}, cached {client.n_cached}, spent ${client.spent:.4f}, "
          f"F tokens/stmt {f_tok:.0f}")
    (out / "spend.json").write_text(json.dumps({"fresh_calls": client.n_fresh, "usd": client.spent}))


def preds_from_raw(d):
    """Independent re-derivation of (id -> label) for B1, B2 k=12 vote, F_full from a run directory."""
    from collections import Counter
    from statistics import median_low

    from verify import IDX, LABELS
    load = lambda f: [json.loads(l) for l in open(d / f, encoding="utf-8")]
    b1 = {r["id"]: r["pred"] for r in load("B1.jsonl")}
    b2 = {}
    for r in load("B2.jsonl"):
        votes = [s["pred"] for s in r["samples"][:K]]
        c = Counter(votes)
        top = [l for l in c if c[l] == max(c.values())]
        b2[r["id"]] = top[0] if len(top) == 1 else LABELS[median_low(sorted(IDX[v] for v in votes))]
    f = {r["id"]: r["outputs"]["judge_post"]["label"] for r in load("FULL.jsonl")}
    skip = np.mean([r["skip"] for r in load("FULL.jsonl")])
    return {"B1_single_meta": b1, "B2_vote_k12": b2, "F_full": f}, skip


def report():
    from verify import point_metrics
    sample = pd.read_csv(ROOT / "data/sample_300.csv", dtype=str, keep_default_na=False)
    ids, gold = sample["id"].tolist(), sample["label"].tolist()
    runs = {"main": ROOT / "results/raw"}
    for n in (1, 2):
        if (OUT / f"r{n}" / "FULL.jsonl").exists():
            runs[f"rep{n}"] = OUT / f"r{n}"
    table, skips = {}, {}
    for run, d in runs.items():
        p, skips[run] = preds_from_raw(d)
        for cond, m in p.items():
            assert len(m) == 300
            pm = point_metrics(gold, [m[i] for i in ids])
            table[(cond, run)] = (pm["f1_6"], pm["f1_2"])
    # main-run values must equal the published preds (sanity)
    pub = {"B1_single_meta": "B1_single_meta", "B2_vote_k12": "B2_vote_meta_kmatched", "F_full": "F_full"}
    for cond, f in pub.items():
        d = pd.read_csv(ROOT / f"results/preds_{f}.csv", dtype=str).set_index("id").loc[ids]
        assert abs(point_metrics(gold, d["pred"].tolist())["f1_6"] - table[(cond, "main")][0]) < 1e-12
    names = list(runs)
    lines = ["| Condition | Metric | " + " | ".join(names) + " | mean | range (max−min) |",
             "|---|---|" + "---|" * len(names) + "---|---|"]
    for cond in ("B1_single_meta", "B2_vote_k12", "F_full"):
        for mi, metric in enumerate(("6-way macro-F1", "binary macro-F1")):
            v = [table[(cond, r)][mi] for r in names]
            lines.append(f"| {cond} | {metric} | " + " | ".join(f"{x:.3f}" for x in v)
                         + f" | {np.mean(v):.3f} | {max(v) - min(v):.3f} |")
    lines += ["", "| Gap (F_full minus …) | Metric | " + " | ".join(names) + " | same sign in every run? |",
              "|---|---|" + "---|" * len(names) + "---|"]
    for other in ("B1_single_meta", "B2_vote_k12"):
        for mi, metric in enumerate(("6-way macro-F1", "binary macro-F1")):
            g = [table[("F_full", r)][mi] - table[(other, r)][mi] for r in names]
            same = all(x < 0 for x in g) or all(x > 0 for x in g)
            lines.append(f"| {other} | {metric} | " + " | ".join(f"{x:+.3f}" for x in g)
                         + f" | {'yes' if same else 'NO'} ({'F worse' if all(x < 0 for x in g) else 'F better' if all(x > 0 for x in g) else 'sign flips'}) |")
    lines += ["", "Rebuttal skip rate per run: " + ", ".join(f"{r} {skips[r]:.1%}" for r in names)]
    spend = [json.loads((OUT / f"r{n}" / "spend.json").read_text()) for n in (1, 2) if (OUT / f"r{n}" / "spend.json").exists()]
    lines.append("Spend for the replicates: " + ", ".join(f"${s['usd']:.4f} ({s['fresh_calls']} calls)" for s in spend))
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stability_table.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", type=int)
    ap.add_argument("--max-usd", type=float, default=2.0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(replicate(a.replicate, a.max_usd))
