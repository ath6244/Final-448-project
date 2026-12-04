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

## Demo
`scripts/demo.py` runs the full courtroom (F_full) on one statement and shows each step in a panel: the
statement and its metadata (leakage-corrected history), Claim Analyzer, Prosecutor and Defender (argument, honest
p_true, confidence), the Context Analyst's prior, the skip-rule check with its numbers, the rebuttals, the Judge
before and after rebuttal, then the gold label next to B1's prediction. Every step shows its tokens, $ and whether
it came from the cache.

```bash
python scripts/demo.py --list-examples             # ids of the rebuttal-fixed / rebuttal-broke / confident-correct cases
python scripts/demo.py --id 11443 --pause          # Enter between steps, to talk through each one
python scripts/demo.py --id 9200 --offline         # never touches the API: fails fast if a call is not cached
python scripts/demo.py --text "..." --speaker "Donald Trump" --party republican --venue "a rally"
```

- `--id` accepts any LIAR id (`11443` or `11443.json`). The three example ids and every id in
  `data/sample_300.csv` are already cached, so they run instantly, cost $0 and work without internet.
  This was checked with all non-loopback networking blocked in the process.
- `--text` runs a statement that is not in LIAR, so there is no gold label. If `--speaker` matches a LIAR
  speaker, their PolitiFact record is used as history; the new statement is not part of that record, so it
  needs no leakage correction. New text needs the network the first time (about $0.002), then it is cached.
  One custom example is already cached:
  `--text "The United States has the highest corporate tax rate in the developed world." --speaker "Donald Trump" --venue "a campaign rally"`.
- On Windows, set `PYTHONIOENCODING=utf-8` if the terminal shows garbled box characters.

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
**$1.11 total** (gpt-4o-mini, 8,757 API calls, 2026-12-02): $0.99 for the main 300-statement run, the rest for the
6-statement pilot, three prompt-development runs on the valid split and one custom demo statement. Re-running anything is $0 (cache).
