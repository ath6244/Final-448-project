# Fact-Check Courtroom

Does a multi-agent "courtroom" (claim analyzer → prosecutor/defender → context analyst → one rebuttal round → judge)
beat a single LLM on LIAR **given the same information and the same token budget**?

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows; use .venv/bin/python elsewhere
cp .env.example .env    # then put your OPENAI_API_KEY in .env
```

## Phases
```bash
# 0. data, leakage evidence, sample (seed 42, 50/label from test = 300; prompt-dev sample from valid)
python scripts/make_sample.py               # --n-per-class N to scale (max 92: pants-fire limit)
python scripts/check_leakage.py             # -> results/leakage_check.txt
python -m pytest -q

# 1. mock end-to-end (no API, $0)
python scripts/run.py --dry-run --run-name dryrun
python scripts/evaluate.py --run-name dryrun     # -> results/dryrun/, figures/dryrun/

# 1b. real pilot: one statement per label (subset of the 300, so it is reused from cache later)
python scripts/run.py --per-label 1 --run-name pilot6

# 2. real full run + evaluation (resumable: every call is cached in cache/llm_cache.sqlite)
python scripts/run.py --run-name main --max-usd 15
python scripts/evaluate.py --run-name main       # -> results/summary.md, results/preds_*.csv, figures/
```
Provider swap: `--model <name> --base-url <url> --price-in <$/1M> --price-out <$/1M>`.

## Design notes
- **Leakage fix.** LIAR's speaker credit-history counts include the statement's own label. All models see only
  `hist_* = raw − 1 in the own-label bucket` (no-op for `true`, floor 0). Raw counts are dropped from
  `data/sample_300.csv`. Evidence in `results/leakage_check.txt`.
- **Fairness.** B1/B2 get exactly the metadata text the Context Analyst gets (`fcc.data.format_metadata`). Every
  condition that outputs a label uses the identical label-definition block (`prompts/label_definitions.txt`).
- **Matched compute.** B2 samples B1 at T=0.7 (k up to 11, auto-extended if the token-matched k is larger); the
  evaluator picks k whose mean tokens/statement is closest to F_full's.
- **Shared runs.** A2 (judge before rebuttal) and F_full come from the same run on identical upstream outputs; A1
  reuses the same analyzer/prosecutor/defender calls via the cache.
- **Vote ties** → `statistics.median_low` of all k ordinal votes.
- **Latency** for the pipeline is the critical path (parallel stages count once).
- Prompts were not tuned on the test sample. Two revisions were made on `data/valid_30.csv` only
  (`scripts/dev_check.py`); history, snapshots and diagnostics in `results/prompt_dev/`.

## Cost actually spent
**$1.11 total** (gpt-4o-mini, 8,748 API calls, 2026-12-02): $0.99 for the main 300-statement run, the rest for the
6-statement pilot and three prompt-development runs on the valid split. Re-running anything is $0 (cache).
