# Results audit

Scope: every number in `results/summary.md` and `README.md`, checked against the raw evidence: `data/raw/test.tsv`,
`results/preds_*.csv`, `results/raw/*.jsonl` and the SQLite cache holding every prompt and response sent to the
model. No existing code or result file was modified. Reproduce with:

```bash
python audit/verify.py        # A: independent recomputation        -> audit/verify_report.txt
python audit/bughunt.py       # B: bug hunt (PASS/FAIL + evidence)   -> audit/bughunt_report.txt
python audit/transcripts.py   # C: 10 random F_full transcripts      -> audit/transcripts_sample.md
```

`audit/verify.py` imports nothing from the project package (`fcc/`) or `scripts/`. Metrics come from
scikit-learn; the bootstrap, McNemar (scipy binomial), Holm, ECE and the token accounting were written from
scratch. `audit/bughunt.py` reuses only those audit functions and reads the cache directly, so it checks what the
model actually received, not what the code intended to send.

## Bottom line

- **Every reported number reproduces.** That is 210 metric, CI and test comparisons, all within rounding
  (largest metric difference < 0.0005; largest token difference 0.49, which is integer rounding of a mean). The
  debate statistics and the matched k also reproduce exactly.
- **No bug changes any reported number.**
- **One interpretive claim must change.** The memorization probe is statistically indistinguishable from the plain
  single-call baseline B0, so its result is not evidence of memorization (finding 3 below).
- **Two framing notes should be added:** compute is matched on tokens, not dollars; and ECE depends on the binning
  convention.

## A. Independent recomputation: what matched

| Check | Result |
|---|---|
| 300 rows per condition, the same 300 ids everywhere, 50 per gold label, gold = test.tsv, no duplicates, every pred one of the 6 labels | **PASS**, all 8 conditions |
| Accuracy, 6-way / binary / binary-sensitivity macro-F1, ordinal MAE, QWK (sklearn) | **match** |
| 95% bootstrap CIs (10,000, seed 0) | **match** |
| $/statement, tokens/statement, JSON-fallback counts | **match** |
| Paired bootstrap Δ macro-F1 (6-way, binary) vs F_full, CIs, p, Holm p | **match** |
| Exact McNemar (6-way, binary), discordant counts, Holm p | **match** |
| Only significant result after Holm: P_memorization > F_full on 6-way macro-F1 (Holm p = 0.004) | **confirmed** |
| Judge sides: prosecutor 165 / defender 62 / neither 73 | **match** |
| Rebuttal flips: 12 wrong→right, 16 right→wrong, 25 wrong→wrong (53 changed, 247 unchanged) | **match** |
| Skip rate 12/300 = 4.0%; mean judge p_true 0.353; gold-true predicted true 2/50 = 4% | **match** |
| Matched k: F 4,994.5 tokens/statement; B2 k=12 4,932.4; k=13 would be about 5,343 (further away) | **match** |
| ECE: F 0.177, B1 0.141, A2 0.158, B2(k=12) 0.126, A1 0.113 | **match**, but see finding 5 |

## B. Bug hunt

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Label parsing | **FAIL (negligible)** | 5,676 raw label outputs inspected; 5,675 were exact label strings. **One** B2 sample (11370.json, sample #1) returned the JSON boolean `"label": true`, which the parser accepted as the label "true". Removing that vote leaves the k=5 and k=12 majorities unchanged. 0 retries, 0 fallbacks to the default label. |
| 2 | One label > 40% of predictions | **FAIL (finding, not a bug)** | Predicted "false": **B0 48%**, **B1 41%**, B2 39%, P 39%, F 38%, A2 38% (gold 16.7%). The courtroom almost never predicts the extremes: pants-fire 3/300, true 6/300. No spike at the fallback label "half-true" (13–23%). |
| 3 | Leakage | **PASS** | Correction arithmetic is right for 300/300 rows. For the 250 rows whose raw and corrected counts differ, I searched every cached prompt for the raw-count string: 0 hits in the statement's own prompts. The one context-prompt hit is a validation statement by the same speaker and venue whose *legitimate* history has those counts (LIAR gives tim-kaine an identical count vector on all 54 of his statements). 20 rows are printed in full in `bughunt_report.txt`. |
| 4 | Label-definition block identical | **PASS** | One SHA-256 across B0, B1, B2, P, the F and A1 judges (pre and post) and the context analyst. The `p_true` definition is also identical across all 11 agent/condition roles that use it. |
| 5 | Voting | **PASS** | B2 majority recomputed from the stored samples: 0/300 mismatches at k=5 and at k=12. Stored samples equal the raw cached responses. Ties: 11 at k=5, 17 at k=12, all resolved by median_low as documented (e.g. 6×false vs 6×pants-fire → pants-fire). All 12 samples agree on 33% of statements. |
| 6 | A2 vs F inputs | **PASS** | 288/288 debated statements: the pre- and post-rebuttal judge prompts are byte-identical apart from the rebuttal section. 12/12 skipped statements used a single shared judge call (same cache key). Judge labels in FULL.jsonl equal the cached responses. A1 reused F's analyzer, prosecutor and defender outputs on 300/300. |
| 7 | No test-set prompt tuning | **PASS, with caveat** | Git cannot show the prompt timeline: the repo was created after prompt development, so `prompts/` has one commit. The cache can: intermediate judge prompt v1 ran on 59 validation calls and **0 test calls**. The final prompts first touched a test statement at 09:35:44, after the last validation call at 09:08:36. **Caveat:** the decision to tune was triggered by the v0 pilot on 6 test statements (114 calls, as the original plan required). Those 6 are among the 300; their v0 outputs are not used in any reported result. |
| 8 | P_memorization vs B0 (never compared before) | **new result** | P − B0: 6-way macro-F1 +0.026 [−0.015, +0.068], p_boot 0.22; binary −0.001, p 0.98; McNemar 6-way p 0.64 (22 vs 18 discordant). P − B2(k=12): +0.024, p 0.31. **P and B0 give the identical label on 69% of statements.** Unadjusted and exploratory; not part of the pre-planned Holm family. |

## Findings, by severity

1. **Low (no numeric effect): a JSON boolean was accepted as a label.** `norm_label` lower-cases `str(True)` to
   "true". It happened once in 5,676 outputs and changed no vote. Report it as-is, or treat booleans as invalid in
   future runs.
2. **Finding: strong "false" bias.** The single-call baselines predict "false" for 41–48% of a balanced sample. The
   courtroom narrows this but compresses predictions toward the middle-low labels (pants-fire 1%, true 2%). This
   belongs in the error analysis; it is not a bug.
3. **Medium (interpretation): the memorization probe does not show memorization.** The README says the best 6-way
   score "came from simply asking the model what PolitiFact rated the statement, which points to recall of
   PolitiFact verdicts rather than reasoning." The audit shows P is statistically indistinguishable from B0, an
   ordinary fact-check prompt, and agrees with it on 69% of labels. So P only shows that asking for PolitiFact's
   verdict does as well as asking for a fact-check. It does not separate recall from reasoning. Memorization
   remains a plausible confound but is **not demonstrated** by this experiment.
4. **Low (framing): compute is matched on tokens, not cost.** B2 at k=12 matches F on total tokens (4,932 vs
   4,995), but F's tokens are 23% output versus B2's 5%. So B2 costs 33% less ($0.00085 vs $0.00127 per statement).
   Matching on dollars would give B2 roughly k=18. That would only strengthen B2, so the conclusion stands; the
   report should say "token-matched".
5. **Low (framing): ECE depends on the binning convention.** 78–93% of the agents' `p_true` values fall exactly on
   a decile edge (0.1, 0.2, …). Bins closed on the left reproduce the reported values; bins closed on the right
   give F 0.169, B1 0.140, A2 0.161, B2 0.115, A1 0.111. F is the worst-calibrated condition under both
   conventions. Report "≈0.17–0.18" or state the convention.
6. **Info: ties.** At even k=12, 17 statements (5.7%) were decided by the tie-break rule. That is documented, but
   worth one sentence.

## Which report numbers or claims must change

| Where | Current | Change |
|---|---|---|
| README summary paragraph | "...which points to recall of PolitiFact verdicts rather than reasoning." | "...but this probe was statistically indistinguishable from the plain single-call baseline (B0), so it does not by itself show memorization." |
| README Limitations, "Memorization" | "...much of every condition's performance is likely recall of PolitiFact verdicts..." | Memorization is a plausible but undemonstrated confound: the probe matched B0 (Δ = +0.026, p = 0.22; identical labels on 69%). |
| README conditions table / headline | "same compute" | "same token budget (k=12 costs 33% less in dollars)" |
| README calibration bullet | "F 0.177, A2 0.158, B1 0.141, B2 0.126" | Add "(10 equal-width bins, left-closed)", or give ranges: F 0.17–0.18, B1 0.14, A2 0.16, B2 0.12–0.13. |
| New, optional | – | Add the P vs B0 comparison (exploratory, unadjusted). Mention the "false" over-prediction (B0 48%) and the courtroom's avoidance of the extremes. |
| Numeric tables in README / summary.md | – | **No changes needed.** |

## D. Stability check (not run: needs approval because it costs money)

Plan: re-run B1, B2 (k=12) and F_full on the same 300 statements in a **separate cache file** (`cache/stability.sqlite`).
Identical prompts then get fresh samples at the same temperatures, and the main cache and results are untouched.
Then compare 6-way macro-F1 between the runs, to see whether the ~0.06 F-vs-B2 gap exceeds run-to-run noise.
Projected cost from the main run's per-statement costs (B1 $0.00007, B2 k=12 $0.00085, F with both judge calls
≈ $0.00151): **about $0.73 per replicate** (two replicates ≈ $1.46).
