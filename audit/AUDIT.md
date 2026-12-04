# Results audit

Scope: every number in `results/summary.md` and `README.md`, checked against the raw evidence: `data/raw/test.tsv`,
`results/preds_*.csv`, `results/raw/*.jsonl` and the SQLite cache holding every prompt and response sent to the
model. No result file was modified. After the audit, the README wording was corrected and the label parser made
explicit about JSON booleans (see "Changes made after the audit"). Reproduce with:

```bash
python audit/verify.py                    # A: independent recomputation       -> audit/verify_report.txt
python audit/bughunt.py                   # B: bug hunt (PASS/FAIL + evidence)  -> audit/bughunt_report.txt
python audit/transcripts.py               # C: 10 random F_full transcripts     -> audit/transcripts_sample.md
python audit/stability.py --replicate 1   # D: fresh re-run in cache/stability_r1.sqlite (costs ~$0.73)
python audit/stability.py --replicate 2   #    fresh re-run in cache/stability_r2.sqlite (costs ~$0.73)
python audit/stability.py --report        #    -> audit/stability/stability_table.md
python audit/skepticism.py                # E: binary lean and label distribution -> audit/skepticism_table.md
```

`audit/verify.py` imports nothing from the project package (`fcc/`) or `scripts/`. Metrics come from
scikit-learn; the bootstrap, McNemar (scipy binomial), Holm, ECE and the token accounting were written from
scratch. `audit/bughunt.py` and `audit/skepticism.py` reuse only those audit functions. `audit/bughunt.py` reads the
cache directly, so it checks what the model actually received. `audit/stability.py` re-runs the conditions
through the project pipeline, but with a separate cache file per replicate. The main cache's SHA-256 was recorded
before the replicates and verified unchanged afterwards (`audit/main_cache_sha256_before.txt`).

## Bottom line

- **Every reported number reproduces.** That is 210 metric, CI and test comparisons, all within rounding. The
  debate statistics and the matched k reproduce exactly.
- **No bug changes any reported number.** The one parser quirk (a JSON boolean label) affected one vote and
  changed no prediction.
- **The main result holds across runs.** In two fresh replicates, F_full stayed below both B1 and the
  token-matched B2 on 6-way and on binary macro-F1 in every run. The 6-way gap to B2 (−0.046 to −0.077) is larger
  than run-to-run noise in F_full (range 0.026) or in B2 (range 0.005).
- **One claim was wrong and has been fixed in the README.** The memorization probe is indistinguishable from B0, so
  it does not show memorization.
- **The courtroom is not more FALSE-leaning than B1 on binary labels.** Its distinctive bias is avoiding the extreme
  labels. Every condition except A1 leans FALSE.

## A. Independent recomputation: what matched

| Check | Result |
|---|---|
| 300 rows per condition, the same 300 ids everywhere, 50 per gold label, gold = test.tsv, no duplicates, every pred one of the 6 labels | **PASS**, all 8 conditions |
| Accuracy, 6-way / binary / binary-sensitivity macro-F1, ordinal MAE, QWK (sklearn) | **match** |
| 95% bootstrap CIs (10,000, seed 0) | **match** |
| $/statement, tokens/statement, JSON-fallback counts | **match** (largest difference 0.49 tokens: integer rounding of a mean) |
| Paired bootstrap Δ macro-F1 (6-way, binary) vs F_full, CIs, p, Holm p | **match** |
| Exact McNemar (6-way, binary), discordant counts, Holm p | **match** |
| Only significant result after Holm: P_memorization > F_full on 6-way macro-F1 (Holm p = 0.004) | **confirmed** |
| Judge sides: prosecutor 165 / defender 62 / neither 73 | **match** |
| Rebuttal flips: 12 wrong→right, 16 right→wrong, 25 wrong→wrong (53 changed, 247 unchanged) | **match** |
| Skip rate 12/300 = 4.0%; mean judge p_true 0.353; gold-true predicted true 2/50 = 4% | **match** |
| Matched k: F 4,994.5 tokens/statement; B2 k=12 4,932.4; k=13 would be about 5,343 (further away) | **match** |
| ECE: F 0.177, B1 0.141, A2 0.158, B2(k=12) 0.126, A1 0.113 | **match** with left-closed bins (see finding 5) |

## B. Bug hunt

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Label parsing | **FAIL (negligible, now fixed)** | 5,676 raw label outputs inspected; 5,675 were exact label strings. **One** B2 sample (11370.json, sample #1) returned the JSON boolean `"label": true`. The old parser accepted it as "true" only by accident (`str(True).lower()`). Removing that vote leaves the k=5 and k=12 majorities unchanged. 0 retries, 0 fallbacks to the default label. |
| 2 | One label > 40% of predictions | **FAIL (finding, not a bug)** | Predicted "false": **B0 48%**, **B1 41%**, B2 39%, P 39%, F 38%, A2 38% (gold 16.7%). See section E. |
| 3 | Leakage | **PASS** | Correction arithmetic is right for 300/300 rows. For the 250 rows whose raw and corrected counts differ, I searched every cached prompt for the raw-count string: 0 hits in the statement's own prompts. The one context-prompt hit is a validation statement by the same speaker and venue whose *legitimate* history has those counts (LIAR gives tim-kaine an identical count vector on all 54 of his statements). 20 rows are printed in full in `bughunt_report.txt`. |
| 4 | Label-definition block identical | **PASS** | One SHA-256 across B0, B1, B2, P, the F and A1 judges (pre and post) and the context analyst. The `p_true` definition is also identical across all 11 roles that use it. |
| 5 | Voting | **PASS** | B2 majority recomputed from the stored samples: 0/300 mismatches at k=5 and at k=12. Stored samples equal the raw cached responses. Ties: 11 at k=5, 17 at k=12, all resolved by median_low as documented. All 12 samples agree on 33% of statements. |
| 6 | A2 vs F inputs | **PASS** | 288/288 debated statements: the pre- and post-rebuttal judge prompts are byte-identical apart from the rebuttal section. 12/12 skipped statements used a single shared judge call. A1 reused F's analyzer, prosecutor and defender outputs on 300/300. |
| 7 | No test-set prompt tuning | **PASS, with caveat** | Git cannot show the timeline (one prompt commit; the repo was created after tuning). The cache can: intermediate judge prompt v1 ran on 59 validation calls and **0 test calls**. The final prompts first touched a test statement at 09:35:44, after the last validation call at 09:08:36. **Caveat:** the decision to tune followed the v0 pilot on 6 test statements (114 calls, as the original plan required). Those 6 are among the 300; their v0 outputs are not in any reported result. |
| 8 | P_memorization vs B0 (never compared before) | **new result** | P − B0: 6-way macro-F1 +0.026 [−0.015, +0.068], p_boot 0.22; binary −0.001, p 0.98; McNemar 6-way p 0.64. P − B2(k=12): +0.024, p 0.31. **P and B0 give the identical label on 69% of statements.** Exploratory and unadjusted. |

## C. Transcript sample

`audit/transcripts_sample.md` holds 10 random F_full transcripts (numpy `default_rng(1)`), untruncated, for manual
reading. In this sample F_full is correct on 4/10 and B1 on 3/10; both miss every gold-"true" statement.

## D. Stability: does the gap survive a fresh run?

The two replicates re-ran B1, B2 (k=12) and F_full on the same 300 statements, each in its own new cache file, so
every call was a fresh sample at the original temperatures (0.3 for agents and B1, 0.7 for B2 samples).

| Condition | Metric | main | rep1 | rep2 | mean | range (max−min) |
|---|---|---|---|---|---|---|
| B1_single_meta | 6-way macro-F1 | 0.232 | 0.245 | 0.264 | 0.247 | 0.031 |
| B1_single_meta | binary macro-F1 | 0.641 | 0.648 | 0.647 | 0.645 | 0.007 |
| B2_vote_k12 | 6-way macro-F1 | 0.257 | 0.252 | 0.257 | 0.255 | 0.005 |
| B2_vote_k12 | binary macro-F1 | 0.648 | 0.651 | 0.653 | 0.651 | 0.006 |
| F_full | 6-way macro-F1 | 0.190 | 0.206 | 0.180 | 0.192 | 0.026 |
| F_full | binary macro-F1 | 0.630 | 0.643 | 0.615 | 0.629 | 0.028 |

| Gap (F_full minus …) | Metric | main | rep1 | rep2 | same sign in every run? |
|---|---|---|---|---|---|
| B1_single_meta | 6-way macro-F1 | −0.042 | −0.038 | −0.083 | **yes** (F worse) |
| B1_single_meta | binary macro-F1 | −0.011 | −0.004 | −0.032 | **yes** (F worse) |
| B2_vote_k12 | 6-way macro-F1 | −0.067 | −0.046 | −0.077 | **yes** (F worse) |
| B2_vote_k12 | binary macro-F1 | −0.018 | −0.008 | −0.038 | **yes** (F worse) |

Rebuttal skip rate: main 4.0%, rep1 2.7%, rep2 3.3%. Token-matched k stays 12 (F used 5,028 and 5,014
tokens/statement in the replicates). Spend: $0.7273 and $0.7258.

**Reading.**
- **6-way gaps exceed run-to-run noise.** The F-vs-B2 gap (−0.046 to −0.077) is larger than run-to-run noise in
  F_full (range 0.026) and in B2 (range 0.005).
- **Voting stabilizes B2.** Its 12 votes make it 5–6× more stable than the single-call conditions (range 0.005 vs 0.026–0.031).
- **The main run's B1 was low.** It was the lowest of B1's three runs, so the published F-vs-B1 gap (−0.042) is,
  if anything, smaller than B1's three-run average would give (−0.055).
- **Binary gaps are small.** They are 0.004–0.038, the same order as run-to-run noise in F_full (0.028); only
  their consistent sign is informative.
- **What this does and does not measure.** These replicates capture *sampling* noise of the model with the sample
  held fixed. They do not replace the bootstrap CIs, which capture uncertainty from the choice of 300 statements and
  remain wider (±0.05). A consistent sign across 3 runs strengthens "the courtroom did not beat a single LLM". It
  does not make the 6-way gap significant at the population level.

## E. Skepticism: binary lean and label distribution (all conditions, existing preds)

| Condition | predicted binary FALSE | mean p_true | gold-TRUE → predicted TRUE | gold-FALSE → predicted FALSE | extremes (pants-fire + true) | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_single | 62.3% | 0.357 | 52.0% | 76.7% | 6.7% | 8 | 145 | 34 | 39 | 62 | 12 |
| B1_single_meta | 58.3% | 0.395 | 56.0% | 72.7% | 9.7% | 16 | 122 | 37 | 41 | 71 | 13 |
| B2_vote_meta_k5 | 58.3% | 0.405 | 54.0% | 70.7% | 9.7% | 15 | 116 | 44 | 42 | 69 | 14 |
| B2_vote_meta_kmatched | 58.3% | 0.406 | 56.7% | 73.3% | 9.0% | 16 | 117 | 42 | 39 | 75 | 11 |
| F_full | 60.0% | 0.353 | 53.3% | 73.3% | 3.0% | 3 | 113 | 64 | 70 | 44 | 6 |
| A1_no_context | 50.3% | 0.453 | 64.0% | 64.7% | 4.0% | 3 | 91 | 57 | 70 | 70 | 9 |
| A2_no_rebuttal | 57.3% | 0.362 | 56.7% | 71.3% | 3.7% | 3 | 114 | 55 | 69 | 51 | 8 |
| P_memorization | 59.3% | n/a | 54.7% | 73.3% | 13.0% | 26 | 117 | 35 | 52 | 57 | 13 |

Gold: 50% binary TRUE; 50 per label. P_memorization outputs no p_true.

| Paired comparison (binary prediction) | F says FALSE, other TRUE | F says TRUE, other FALSE | exact two-sided p |
|---|---|---|---|
| F_full vs B1_single_meta | 35 | 30 | 0.620 |
| F_full vs B2_vote_meta_kmatched | 36 | 31 | 0.625 |
| F_full vs B0_single | 31 | 38 | 0.470 |
| F_full vs A1_no_context | 30 | 1 | <0.001 |
| F_full vs A2_no_rebuttal | 12 | 4 | 0.077 |

Mean binary p_true, F_full − B1: −0.041 (95% bootstrap CI −0.069 to −0.014).

**Answer.** On the binary scale the courtroom is **not** more FALSE-leaning than B1: 60.0% vs 58.3% FALSE
(35 vs 30 discordant statements, p = 0.62), with the same recall of gold-TRUE statements (53% vs 56%). The courtroom
differs from B1 in two ways:
1. **It avoids the extreme labels.** 3% of its predictions are pants-fire or true, against 10% for B1. That
   compression is what costs it 6-way macro-F1.
2. **Its stated p_true is slightly lower** (−0.04), without that changing its labels.

All conditions except A1 lean FALSE (57–62% against 50%), so the lean comes from the model, not from debate.
Within the courtroom, **the Context Analyst drives the lean**: removing it (A1) moves 30 statements from FALSE to
TRUE and only 1 the other way (p < 0.001), bringing the FALSE share to 50%.

## Findings, by severity

1. **Medium (interpretation, fixed in README): the memorization probe does not show memorization.** P is
   statistically indistinguishable from B0 and agrees with it on 69% of labels.
2. **Medium (interpretation, fixed in README): the courtroom's pessimism was overstated.** Its mean p_true (0.35)
   is about B0's (0.36), and its binary FALSE rate matches B1's. The README now says the distinctive bias is
   avoiding extreme labels, and that the Context Analyst drives the FALSE lean.
3. **Low (framing, fixed in README): compute is matched on tokens, not cost.** F's tokens are 23% output against
   B2's 5%, so B2 at k=12 costs 33% less. Equal cost would be k≈18, which could only help B2.
4. **Low (no numeric effect, fixed in code): JSON boolean labels.** `norm_label` now maps `true`/`false` booleans
   explicitly, with a unit test. Nothing was re-run; the stored results are unchanged.
5. **Low (framing, fixed in README): ECE depends on the binning convention.** 78–93% of `p_true` values fall exactly
   on a decile edge. Left-closed bins reproduce the reported values; right-closed bins give F 0.169, B1 0.140,
   A2 0.161, B2 0.115, A1 0.111. F is the worst-calibrated condition either way.
6. **Info: ties.** At k=12, 17 statements (5.7%) were decided by the tie-break rule.
7. **Info: strong "false" bias in single-call baselines.** B0 predicts "false" for 48% of a balanced sample.

## Changes made after the audit

| Where | Change |
|---|---|
| README summary | Memorization claim replaced: P was indistinguishable from B0, so it does not by itself show memorization. "Matched compute" → "same number of tokens". |
| README conditions table | B2 k=12: "same token budget (same tokens, not same cost: k=12 costs 33% less; equal cost would be k≈18)". |
| README debate findings | Calibration bullet states the bin convention and the right-closed values. New skepticism bullet (binary lean ≈ B1, extremes avoided, Context Analyst drives the lean). |
| README limitations | Memorization rewritten as an undemonstrated confound with the P-vs-B0 numbers; compute-matching bullet gives tokens vs cost (k≈18); new line on prompt-tuning provenance. |
| README cost | $2.56 total = $1.11 experiment + $1.45 audit replicates. |
| `fcc/agents.py`, `tests/test_core.py` | JSON boolean labels handled explicitly; new test. No results re-run. |
| Numeric tables in README / summary.md | **None needed.** |
