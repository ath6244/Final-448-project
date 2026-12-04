# Fact-Check Courtroom: Multi-Agent LLM Fact-Checking on LIAR

Fact-Check Courtroom is a multi-agent system that rates political statements from the LIAR dataset
(PolitiFact, six ordered truth labels plus speaker metadata). A claim analyzer, a prosecutor, a defender and a
context analyst feed a judge, with one rebuttal round between the two advocates. We compare it against
single-LLM baselines that get **the same information and the same token budget**, on 300 balanced test
statements with gpt-4o-mini. **Headline finding: the courtroom did not beat a single LLM.** With the same
information and the same number of tokens, a 12-sample majority vote over a single prompt scored 0.257 6-way
macro-F1 against the courtroom's 0.190, and every condition landed at about 0.63–0.65 binary macro-F1. None of the
courtroom-vs-baseline differences is statistically significant after Holm correction. The best 6-way score came
from simply asking the model what PolitiFact rated the statement, but this probe was statistically
indistinguishable from the plain single-call baseline (B0), so it does not by itself show memorization.

In our case, the multiple AI agents split one fact-check into roles: a claim analyzer breaks the statement down,
a prosecutor and a defender argue opposite sides, a context analyst weighs the speaker's record, and a judge
decides. This mirrors a human newsroom workflow and replaces what would otherwise be a single model asked for a
verdict in one step; we tested whether that division of labor actually helps.

**Team:** Atharva Herwade Patil (team leader), Anuroop Saini

---

## Architecture

![Pipeline architecture](figures/architecture.png)

| Agent | Sees | Produces |
|---|---|---|
| **Claim Analyzer** | statement, subject, venue | core claim, checkable sub-claims, vague wording, evidence that would settle it (no truth judgment) |
| **Prosecutor** | statement + claim analysis | argument that the statement is false/misleading (≤150 words), key points, and separately its *own honest* `p_true` and confidence |
| **Defender** | statement + claim analysis | argument that the statement is accurate (≤150 words), key points, honest `p_true` and confidence |
| **Context Analyst** | speaker, job, state, party, venue, leakage-corrected history (never the arguments) | prior distribution over the 6 labels + caveats |
| **Judge** | statement, claim analysis, both arguments, rebuttals (if any), context report | 6-way label, `p_true`, rationale (≤120 words), which side was more convincing |

`p_true` is the probability that PolitiFact rated the statement half-true or better. The prosecutor and defender
run in parallel, as do the claim analyzer and the context analyst.

**Rebuttal round.** Each advocate reads the other's opening argument and the context report, replies once
(≤100 words) and updates its honest `p_true`.

**Skip rule.** The rebuttal round is skipped when both honest `p_true` values are on the same side of 0.5, differ
by at most 0.15, and both advocates report high confidence. It fired on 4% of statements.

**Judge before and after.** The judge is called both before and after the rebuttal on identical upstream
outputs, so the no-rebuttal ablation and the flip analysis come from the same arguments.

## The LIAR credit-history leak and our correction

LIAR gives each statement the speaker's "credit history": counts of their barely-true, false, half-true,
mostly-true and pants-fire ratings. **These counts include the statement's own label.** On the test split
(`results/leakage_check.txt`, reproduced by `scripts/check_leakage.py`):

- 1067 of the 1072 non-"true" rows (99.5%) have a count ≥ 1 in their own label's bucket. The train split shows
  the same thing: 8558/8586.
- Speakers with a single statement in the whole dataset have history = exactly 1 in their own bucket in 152/155
  non-"true" cases. All 27 single-statement "true" rows have all-zero history, because there is no "true" bucket.
- Of the 36 test rows with all-zero raw history, 33 are labelled "true".
- A trivial rule (all-zero → "true", otherwise the largest bucket) reaches **45.8%** 6-way accuracy on raw
  counts, against chance at 16.7%. On corrected counts it drops to **23.7%**.

**Correction:** subtract 1 from the row's own-label bucket (no-op for "true"), floored at 0. No agent or baseline
ever sees the raw counts: they are dropped from `data/sample_300.csv`, and history is presented as counts of the
speaker's *other* rated statements plus a total.

## Experimental conditions

All conditions use the same 300 statements (50 per label, seed 42, from the LIAR test split). Every condition that
outputs a label gets the identical label-definition block.

| Condition | What it is | What it isolates |
|---|---|---|
| **B0** single | one call: statement + subject + venue | the model alone, no metadata |
| **B1** single + meta | B0 + the exact metadata text the Context Analyst sees | **the fair single-LLM baseline** (same information as the courtroom) |
| **B2** vote, k=5 | 5 samples of B1 at T=0.7, majority vote | cheap self-consistency |
| **B2** vote, k=12 | 12 samples, k chosen so tokens/statement ≈ the courtroom's (4932 vs 4995) | **same information and same token budget** (same tokens, not same cost: k=12 costs 33% less; equal cost would be k≈18) |
| **F** full | the full courtroom | the system under test |
| **A1** no context | F without the Context Analyst (no speaker metadata anywhere) | value of metadata inside the courtroom |
| **A2** no rebuttal | F's judge called before the rebuttal round | value of the rebuttal round |
| **P** memorization | statement only: "What rating did PolitiFact give this statement?" | how much is recall rather than reasoning |

Vote ties go to the (low) ordinal median of all k votes.

## Results

n = 300 and 95% bootstrap CIs (10,000 resamples). Full tables, paired tests and example transcripts are in
[`results/summary.md`](results/summary.md).

| Condition | 6-way macro-F1 [95% CI] | Binary macro-F1 [95% CI] | 6-way acc. | $ / statement |
|---|---|---|---|---|
| B0 single | 0.255 [0.203, 0.305] | 0.638 [0.582, 0.692] | 0.277 | 0.00006 |
| B1 single + meta | 0.232 [0.183, 0.280] | 0.641 [0.585, 0.693] | 0.250 | 0.00007 |
| B2 vote k=5 | 0.233 [0.184, 0.280] | 0.621 [0.565, 0.674] | 0.253 | 0.00035 |
| **B2 vote k=12 (token-matched)** | **0.257** [0.206, 0.306] | **0.648** [0.592, 0.700] | 0.277 | 0.00085 |
| **F full courtroom** | **0.190** [0.148, 0.234] | **0.630** [0.574, 0.685] | 0.223 | 0.00127 |
| A1 no context | 0.199 [0.155, 0.242] | 0.643 [0.587, 0.697] | 0.227 | 0.00110 |
| A2 no rebuttal | 0.201 [0.157, 0.244] | 0.638 [0.583, 0.692] | 0.237 | 0.00089 |
| P memorization | 0.281 [0.228, 0.330] | 0.637 [0.582, 0.689] | 0.290 | 0.00004 |

![Macro-F1 per condition](figures/main_results.png)

**Significance.** We compared F against every other condition with a paired bootstrap on the macro-F1
difference and an exact McNemar test on accuracy, Holm-corrected. Only one difference is significant:
**P_memorization beats F on 6-way macro-F1** (Δ = 0.091, Holm p = 0.004). The courtroom trails B0 and the
token-matched B2 by about 0.07 6-way macro-F1 (unadjusted p ≈ 0.03), but this does not survive correction.

**Debate dynamics** (F run, 300 statements):
- **The judge leans to the prosecution.** It found the prosecutor more convincing in 165 cases, the defender in
  62 and neither in 73. It sided with the truth-aligned side only 49.0% of the time after rebuttal (53.3% before).
  Gold "true" statements were labelled "true" only 4% of the time.
- **Rebuttal adds noise, not signal.** It changed the judge's 6-way label on 53 statements: 12 wrong → right,
  16 right → wrong and 25 wrong → wrong (247 unchanged). On binary labels it made 7 fixes and 9 breaks.
  The advocates' honest `p_true` gap barely moved (0.294 → 0.281).
- **Calibration** (ECE of binary `p_true`, 10 equal-width bins closed on the left): F 0.177, A2 0.158, B1 0.141,
  B2 (k=12) 0.126. Most `p_true` values sit exactly on a bin edge (0.1, 0.2, …), so ECE depends on the binning
  convention: with right-closed bins F scores 0.169 and B1 0.140. F is the least calibrated under both conventions.
- **Skepticism.** Every condition except A1 leans FALSE, predicting the FALSE side for 57–62% of statements
  against a 50% gold rate. The courtroom's mean `p_true` (0.35) is about B0's (0.36) and slightly below B1's (0.40).
  On binary labels it is **not** more FALSE-leaning than B1 (60.0% vs 58.3% FALSE, p = 0.62). Its distinctive bias
  is avoiding the extreme labels: 3% of its predictions are pants-fire or true, against 10% for B1. The Context
  Analyst drives the FALSE lean: without it (A1), the courtroom predicts FALSE for 50% of statements.

## Conclusion

**Splitting the fact-check across cooperating agents did not beat a single LLM given the same information and
the same token budget.**

- **Scores.** The courtroom scored 0.190 6-way macro-F1, against 0.232 for one call with the same metadata (B1)
  and 0.257 for a 12-sample majority vote using the same number of tokens (B2). On the binary true/false scale
  every system scored about the same (0.63–0.65).
- **Strength of the evidence.** These gaps are not statistically significant after correction. Still, the
  courtroom came out below both baselines in all three independent runs, so a hidden advantage is unlikely.
- **Where the courtroom loses ground.**
  - The judge avoids the extreme ratings (pants-fire or true in only 3% of predictions).
  - The rebuttal round changes answers about as often for the worse as for the better (12 fixed, 16 broken).
  - The speaker-history agent pushes verdicts toward FALSE.
- **Cost.** It also uses about 12× the tokens of a single call, and about 14× the latency (11 s vs 0.8 s per
  statement).
- **Takeaway.** For this task and this model, spending extra compute on simple self-consistency voting works
  better than spending it on debate. Multi-agent collaboration would likely need something a single call cannot
  get, such as retrieved evidence or a stronger model, to pay off.

## Quickstart

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # then set OPENAI_API_KEY=... in .env

python -m pytest -q                    # unit tests (no API calls)

python scripts/make_sample.py          # download LIAR, build data/sample_300.csv (+ valid_30 for prompt dev)
python scripts/check_leakage.py        # -> results/leakage_check.txt

python scripts/run.py --dry-run --run-name dryrun     # whole pipeline on a mock client, $0
python scripts/evaluate.py --run-name dryrun

python scripts/run.py --per-label 1 --run-name pilot6 # real pilot, 6 statements
python scripts/run.py --run-name main --max-usd 15    # all conditions on the 300 statements
python scripts/evaluate.py --run-name main            # -> results/summary.md, results/preds_*.csv, figures/
```

Every LLM call is cached in SQLite (`cache/`), keyed by sha256 of (model, messages, temperature, sample index).
An interrupted run resumes for free, and re-running costs $0. Calls run asynchronously with a concurrency limit
and exponential-backoff retries. A hard spend cap (`--max-usd`) aborts the run if estimated spend exceeds it.
Any OpenAI-compatible provider works via `--model`, `--base-url`, `--price-in` and `--price-out`.

## Demo

**Quickest:** `factcheck.py` runs the full courtroom on one statement and prints one line per agent, then the verdict.

```bash
python factcheck.py                                   # asks for a statement, then optional speaker and party
python factcheck.py "The minimum wage has not been raised at the federal level since 2009."
python factcheck.py --id 9200                         # a LIAR statement; also prints PolitiFact's rating
```

```
Claim Analyzer:  Eighty percent of Wall Street executives and their spouses donations go to Democrats.
Prosecutor:      argues FALSE/misleading - honest p_true 30%
Defender:        argues ACCURATE - honest p_true 40%
Context Analyst: speaker's record suggests false (56%)
Rebuttal:        held - prosecutor 30% -> 20%, defender 40% -> 70%
------------------------------------------------------------
VERDICT: barely-true (p_true 30%)
Why: While it is true that Wall Street donations tend to lean Democratic, the specific figure of eighty percent is not substantiated and lacks clarity regarding definitions and time frames.
PolitiFact said: false
Cost: $0.00124, 4,936 tokens, 7 calls (all from cache, $0 spent now) (+1 extra judge call for the no-rebuttal comparison, not counted)
```

It reuses the pipeline and the cache, so any statement already checked runs instantly, for free and offline. A
network or key problem prints one plain line instead of an error trace.

**Step by step:** `scripts/demo.py` walks through the courtroom on one statement, one panel per step: metadata, claim analysis,
both arguments with honest beliefs, the context prior, the skip-rule check, rebuttals, the judge before and
after, and the gold label next to B1's answer. Each step shows its tokens and cost.

```bash
python scripts/demo.py --list-examples        # rebuttal-fixed / rebuttal-broke / confident-correct ids
python scripts/demo.py --id 11443 --pause     # press Enter between steps
python scripts/demo.py --id 9200 --offline    # never calls the API; fails fast on a cache miss
python scripts/demo.py --text "..." --speaker "Donald Trump" --party republican --venue "a rally"
```

Every statement in `data/sample_300.csv` is cached, so `--id` demos run instantly and without internet. `--text`
takes statements outside LIAR. If the speaker is in LIAR, their PolitiFact record is used as history. On Windows,
set `PYTHONIOENCODING=utf-8` if box characters look garbled.

## Repository layout

```
fcc/                 core package
  config.py          labels, binary mappings, prices, temperatures
  data.py            LIAR loading, leakage correction, sampling, metadata text
  llm.py             async client: cache, retries, spend cap, mock and offline modes
  agents.py          prompt rendering, JSON validation (one retry, then counted fallback), agent calls
  pipeline.py        per-condition runners, skip rule, vote aggregation, cost/latency accounting
  metrics.py         macro-F1, QWK, MAE, bootstrap, paired tests, Holm, ECE
  figures.py         matplotlib figures
prompts/             one prompt file per agent + shared label definitions
scripts/             make_sample, check_leakage, run, evaluate, demo, dev_check (prompt dev on valid split)
tests/               pytest unit tests
data/                LIAR TSVs, sample_300.csv (test), valid_30.csv (prompt development)
results/             summary.md, per-condition predictions, raw run records, leakage check, prompt-dev log
figures/             architecture, main results, cost vs. performance, confusion matrices, rebuttal flips
```

## Cost

**$2.56 in total** (gpt-4o-mini, 21,304 API calls, December 2026).
- **Experiment, $1.11** (8,757 calls): $0.99 for the main 300-statement run; the rest for a 6-statement pilot, three
  prompt-development runs on the validation split and one demo statement.
- **Audit, $1.45** (12,547 calls): two stability replicates of B1, B2 (k=12) and F_full, run in separate cache
  files (see `audit/AUDIT.md`).

Prices used: $0.15 / 1M input tokens and $0.60 / 1M output tokens.

## Reproducibility

- **Data:** LIAR from the `thiagorainmaker77/liar_dataset` mirror (test split: 1283 rows). Sample: 50 statements
  per label, `random_state=42`.
- **Model:** `gpt-4o-mini` through the OpenAI API, with JSON-object response format.
- **Temperatures:** 0.3 for all agents and single-call baselines; 0.7 for the B2 voting samples.
- **Statistics:** bootstrap with 10,000 resamples and seed 0, paired with the courtroom; exact McNemar; Holm
  correction within each test family.
- **Prompt development:** prompts were revised twice, using only 30 validation-split statements, never the test
  sample. The history, prompt snapshots and diagnostics are in `results/prompt_dev/`.
- **Caching:** the cache makes the reported numbers exactly reproducible, but API sampling is not deterministic,
  so a run from an empty cache will differ slightly.

## Limitations

- **Memorization.** Recall of PolitiFact verdicts seen in training data is a plausible confound for every
  condition, but this experiment does not demonstrate it. The "what did PolitiFact rate this?" probe matched the
  plain single-call baseline B0 (6-way macro-F1 Δ = +0.026, p = 0.22, exploratory), and the two gave the
  identical label on 69% of statements.
- **Statistical power.** With n = 300 the 95% CIs on 6-way macro-F1 are about ±0.05 wide, so differences under
  about 0.06 cannot be resolved. A null result here is not evidence of equivalence.
- **One model, no retrieval.** All agents rely on gpt-4o-mini's own knowledge. Debate may behave differently
  with stronger models or with evidence retrieval.
- **Compute matching is by tokens.** B2 at k=12 matches the courtroom's tokens, not its cost or latency. The
  courtroom's tokens are 23% output (B2's are 5%), so B2 costs 33% less; matching on cost would be k≈18. Latency
  is about 11 s vs 1 s per statement.
- **Limited prompt tuning.** Prompt development used only 30 validation statements; better prompts could change
  the courtroom's results.
- **Prompt-tuning provenance.** Prompt tuning used only validation statements, but the decision to tune followed
  the 6-statement test pilot.

## References

- W. Y. Wang. "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection. *ACL*, 2017.
- Y. Du, S. Li, A. Torralba, J. B. Tenenbaum, I. Mordatch. Improving Factuality and Reasoning in Language Models
  through Multiagent Debate. *arXiv:2305.14325*, 2023.
- X. Wang, J. Wei, D. Schuurmans, Q. V. Le, E. Chi, S. Narang, A. Chowdhery, D. Zhou. Self-Consistency Improves
  Chain of Thought Reasoning in Language Models. *ICLR*, 2023.
