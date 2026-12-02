"""Run experimental conditions. Every LLM call is cached, so re-running / resuming is free.

  python scripts/run.py --dry-run --run-name dryrun          # mock client, all conditions
  python scripts/run.py --per-label 1 --run-name pilot6      # real, 6 statements
  python scripts/run.py --run-name main                      # real, full sample
"""
import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from tqdm import tqdm

from fcc.config import DEFAULT_MODEL, LABELS, ROOT
from fcc.llm import LLMClient, SpendCapExceeded
from fcc.paths import run_dirs
from fcc.pipeline import full_accounting, run_full, run_memorization, run_single, run_vote_samples

ALL = ["FULL", "A1", "B0", "B1", "PMEM", "B2"]


async def run_condition(name, fn, rows, raw_dir):
    tasks = [fn(r) for r in rows]
    out = []
    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=name, ncols=80):
        out.append(await f)
    order = {r["id"]: i for i, r in enumerate(rows)}
    out.sort(key=lambda r: order[r["id"]])
    with open(raw_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def matched_k(full_recs, b2_recs):
    f = sum(x["in_tok"] + x["out_tok"] for x in map(lambda r: full_accounting(r, "post"), full_recs))
    s = [x["in_tok"] + x["out_tok"] for r in b2_recs for x in r["samples"]]
    return max(1, round((f / len(full_recs)) / (sum(s) / len(s))))


def per_statement_table(results):
    rows = []
    for name, recs in results.items():
        if name == "FULL":
            for variant, cname in (("post", "F_full"), ("pre", "A2_no_rebuttal")):
                acc = [full_accounting(r, variant) for r in recs]
                rows.append((cname, acc))
        elif name == "A1":
            rows.append(("A1_no_context", [full_accounting(r, "post") for r in recs]))
        elif name == "B2":
            k = len(recs[0]["samples"])
            acc = [{"in_tok": sum(s["in_tok"] for s in r["samples"]),
                    "out_tok": sum(s["out_tok"] for s in r["samples"]),
                    "cost": sum(s["cost"] for s in r["samples"]),
                    "json_fail": sum(s["json_fail"] for s in r["samples"])} for r in recs]
            rows.append((f"B2_vote_meta (all k={k})", acc))
        else:
            rows.append(({"B0": "B0_single", "B1": "B1_single_meta", "PMEM": "P_memorization"}[name], recs))
    return rows


async def main_async(a):
    client = LLMClient(model=a.model, base_url=a.base_url, concurrency=a.concurrency, max_usd=a.max_usd,
                       price_in=a.price_in, price_out=a.price_out, dry_run=a.dry_run)
    df = pd.read_csv(a.sample, dtype=str, keep_default_na=False)
    if a.per_label:
        df = pd.concat([df[df["label"] == l].head(a.per_label) for l in LABELS])
    rows = df.to_dict("records")
    res_dir, _ = run_dirs(a.run_name)
    raw_dir = res_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={client.model} statements={len(rows)} run={a.run_name} -> {raw_dir}")
    conds = a.conditions.split(",")
    fns = {"FULL": lambda r: run_full(client, r, True), "A1": lambda r: run_full(client, r, False),
           "B0": lambda r: run_single(client, r, False), "B1": lambda r: run_single(client, r, True),
           "PMEM": lambda r: run_memorization(client, r),
           "B2": lambda r: run_vote_samples(client, r, a.k_max)}
    results = {}
    try:
        for c in conds:
            results[c] = await run_condition(c, fns[c], rows, raw_dir)
        if "B2" in results and "FULL" in results and not a.no_extend_k:
            k = matched_k(results["FULL"], results["B2"])
            print(f"token-matched k for B2 = {k}")
            if k > a.k_max:
                print(f"extending B2 to k={k} samples (first {a.k_max} are cached)")
                results["B2"] = await run_condition(
                    "B2", lambda r: run_vote_samples(client, r, k), rows, raw_dir)
    except SpendCapExceeded as e:
        print(f"\nABORTED: {e}. Completed calls are cached; rerun to resume.")
        sys.exit(2)

    n = len(rows)
    print(f"\nPer-statement usage (cached calls counted at their original token cost); "
          f"projection for {a.project_n} statements")
    print(f"{'condition':32s} {'in_tok':>8s} {'out_tok':>8s} {'$/stmt':>10s} {'proj $':>8s} {'jsonfail':>8s}")
    for name, acc in per_statement_table(results):
        i = sum(x["in_tok"] for x in acc) / n
        o = sum(x["out_tok"] for x in acc) / n
        c = sum(x["cost"] for x in acc) / n
        jf = sum(x["json_fail"] for x in acc)
        print(f"{name:32s} {i:8.0f} {o:8.0f} {c:10.5f} {c * a.project_n:8.2f} {jf:8d}")
    total, ncalls = client.cache.total_spend(client.model)
    print(f"\nfresh calls this run: {client.n_fresh} (${client.spent:.4f}); cached hits: {client.n_cached}")
    print(f"total spend recorded in cache for {client.model}: ${total:.4f} over {ncalls} calls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(ALL))
    ap.add_argument("--sample", default=str(ROOT / "data" / "sample_300.csv"))
    ap.add_argument("--per-label", type=int, default=0, help="use only the first N rows of each label")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--dry-run", action="store_true", help="mock client returning random valid JSON")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-usd", type=float, default=15.0)
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--k-max", type=int, default=11)
    ap.add_argument("--no-extend-k", action="store_true",
                    help="do not extend B2 beyond --k-max when the token-matched k is larger")
    ap.add_argument("--project-n", type=int, default=300)
    a = ap.parse_args()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
