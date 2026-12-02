# Fact-Check Courtroom — results (dryrun)

- **Model:** `mock`  
- **Date:** 2026-12-02  
- **Sample:** 300 LIAR test statements, gold counts {'pants-fire': 50, 'false': 50, 'barely-true': 50, 'half-true': 50, 'mostly-true': 50, 'true': 50} (seed 42)  
- **Total API spend (all calls ever made into this cache, incl. pilots):** $1.2887 over 15418 calls  
- **Bootstrap:** 10000 resamples, seed 0; paired tests vs F_full, Holm-corrected within each test family (7 comparisons).
- **Token-matched k for B2:** k = **8** (B2 mean tokens/stmt 3465 vs F_full 3314; k available up to 11)
- Speaker credit history is leakage-corrected everywhere (see `results/leakage_check.txt`). B1/B2 receive exactly the metadata text the Context Analyst receives.

## Performance (point estimate [95% bootstrap CI])

| condition | acc 6-way | macro-F1 6-way | macro-F1 binary | macro-F1 binary-sens | acc binary | ordinal MAE | QWK |
|---|---|---|---|---|---|---|---|
| B0_single | 0.153 [0.113, 0.197] | 0.152 [0.112, 0.193] | 0.456 [0.398, 0.512] | 0.474 [0.419, 0.529] | 0.457 | 2.097 [1.927, 2.267] | -0.127 [-0.238, -0.010] |
| B1_single_meta | 0.150 [0.110, 0.193] | 0.150 [0.109, 0.190] | 0.480 [0.423, 0.536] | 0.510 [0.453, 0.567] | 0.480 | 1.997 [1.833, 2.167] | -0.030 [-0.142, 0.079] |
| B2_vote_meta_k5 | 0.173 [0.130, 0.217] | 0.173 [0.130, 0.215] | 0.522 [0.465, 0.578] | 0.528 [0.472, 0.584] | 0.523 | 1.777 [1.627, 1.927] | 0.081 [-0.030, 0.190] |
| B2_vote_meta_kmatched | 0.150 [0.110, 0.190] | 0.148 [0.108, 0.187] | 0.475 [0.417, 0.531] | 0.475 [0.420, 0.531] | 0.477 | 1.863 [1.713, 2.013] | -0.034 [-0.139, 0.073] |
| F_full | 0.157 [0.117, 0.200] | 0.157 [0.116, 0.197] | 0.510 [0.452, 0.566] | 0.515 [0.458, 0.570] | 0.510 | 1.980 [1.820, 2.143] | -0.008 [-0.120, 0.102] |
| A1_no_context | 0.133 [0.097, 0.173] | 0.131 [0.094, 0.168] | 0.486 [0.429, 0.541] | 0.470 [0.416, 0.525] | 0.487 | 1.987 [1.837, 2.140] | -0.042 [-0.150, 0.066] |
| A2_no_rebuttal | 0.150 [0.110, 0.190] | 0.150 [0.110, 0.190] | 0.473 [0.415, 0.530] | 0.457 [0.402, 0.513] | 0.473 | 2.050 [1.890, 2.213] | -0.046 [-0.155, 0.062] |
| P_memorization | 0.173 [0.130, 0.217] | 0.176 [0.133, 0.218] | 0.512 [0.453, 0.566] | 0.535 [0.478, 0.591] | 0.513 | 1.893 [1.737, 2.060] | 0.028 [-0.090, 0.141] |

## Cost and reliability (per statement; cached calls counted at original token cost)

| condition | in tok/stmt | out tok/stmt | total tok/stmt | $ / stmt | latency s (critical path) | JSON fallbacks |
|---|---|---|---|---|---|---|
| B0_single | 346 | 9 | 355 | 0.000057 | 1.19 | 0 |
| B1_single_meta | 420 | 9 | 429 | 0.000068 | 1.21 | 0 |
| B2_vote_meta_k5 | 2123 | 45 | 2169 | 0.000346 | 1.84 | 2 |
| B2_vote_meta_kmatched | 3393 | 72 | 3465 | 0.000552 | 1.97 | 4 |
| F_full | 2875 | 439 | 3314 | 0.000695 | 5.23 | 1 |
| A1_no_context | 2290 | 400 | 2690 | 0.000584 | 5.23 | 2 |
| A2_no_rebuttal | 1904 | 311 | 2214 | 0.000472 | 3.85 | 1 |
| P_memorization | 269 | 5 | 274 | 0.000043 | 1.19 | 0 |

## Paired comparisons: F_full minus other condition

Δ > 0 means F_full is better. p boot = two-sided paired bootstrap on the macro-F1 difference; McNemar = exact test on per-statement correctness. Holm-adjusted p in parentheses.

| F_full vs | Δ macro-F1 6-way [95% CI] | p boot (Holm) | Δ macro-F1 binary [95% CI] | p boot (Holm)  | McNemar 6-way acc p (Holm); F-only/other-only correct | McNemar binary acc p (Holm) |
|---|---|---|---|---|---|---|
| B0_single | 0.005 [-0.056, 0.064] | 0.8742 (1.0000) | 0.054 [-0.030, 0.135] | 0.1980 (1.0000) | 1.0000 (1.0000); 44/43 | 0.2326 (1.0000) |
| B1_single_meta | 0.007 [-0.049, 0.064] | 0.7982 (1.0000) | 0.030 [-0.049, 0.110] | 0.4556 (1.0000) | 0.9099 (1.0000); 40/38 | 0.5124 (1.0000) |
| B2_vote_meta_k5 | -0.016 [-0.072, 0.040] | 0.5904 (1.0000) | -0.012 [-0.089, 0.065] | 0.7500 (1.0000) | 0.6445 (1.0000); 35/40 | 0.7985 (1.0000) |
| B2_vote_meta_kmatched | 0.009 [-0.050, 0.067] | 0.7628 (1.0000) | 0.035 [-0.043, 0.113] | 0.3952 (1.0000) | 0.9111 (1.0000); 41/39 | 0.4534 (1.0000) |
| A1_no_context | 0.026 [-0.029, 0.080] | 0.3502 (1.0000) | 0.024 [-0.054, 0.101] | 0.5634 (1.0000) | 0.4828 (1.0000); 40/33 | 0.6208 (1.0000) |
| A2_no_rebuttal | 0.007 [-0.049, 0.062] | 0.8190 (1.0000) | 0.037 [-0.040, 0.113] | 0.3498 (1.0000) | 0.9076 (1.0000); 38/36 | 0.3964 (1.0000) |
| P_memorization | -0.019 [-0.081, 0.044] | 0.5526 (1.0000) | -0.002 [-0.080, 0.077] | 0.9760 (1.0000) | 0.6785 (1.0000); 44/49 | 1.0000 (1.0000) |

### Significance in plain words (α = 0.05, Holm-adjusted)

- **F_full vs B0_single** (6-way ΔF1 = +0.005, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B1_single_meta** (6-way ΔF1 = +0.007, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_k5** (6-way ΔF1 = -0.016, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_kmatched** (6-way ΔF1 = +0.009, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A1_no_context** (6-way ΔF1 = +0.026, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A2_no_rebuttal** (6-way ΔF1 = +0.007, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs P_memorization** (6-way ΔF1 = -0.019, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.

## Debate dynamics (F_full run)

- Rebuttal skip rate: **8.3%** (25/300); A1 (no context) skip rate: 8.3%
- Judge flips pre→post rebuttal, 6-way label: unchanged: 67, wrong->right: 38, right->wrong: 36, wrong->wrong: 159
- Judge flips pre→post rebuttal, binary label: unchanged: 161, wrong->right: 75, right->wrong: 64, wrong->wrong: 0
- Judge (post) found more convincing: {'prosecutor': 99, 'defender': 97, 'neither': 104}; sided with the truth-aligned side (defender if gold is TRUE-binary, else prosecutor): post 33.0%, pre 36.7%
- Prosecutor/defender honest p_true on the 275 debated statements: mean |gap| before 0.334 → after 0.343; same side of 0.5 before 48.4% → after 52.0%

## Calibration (binary p_true = P(half-true or better))

| condition | ECE (10 bins, binary p_true) | mean p_true | share gold TRUE |
|---|---|---|---|
| F_full | 0.235 | 0.497 | 0.500 |
| B1_single_meta | 0.227 | 0.489 | 0.500 |
| A2_no_rebuttal | 0.289 | 0.494 | 0.500 |
| B2_vote_meta_kmatched | 0.074 | 0.502 | 0.500 |
| A1_no_context | 0.256 | 0.532 | 0.500 |

## Example transcripts (truncated)

#### Rebuttal fixed the answer
- **id** 1950.json — **gold:** `pants-fire` — judge pre: `barely-true` → post: `pants-fire` (rebuttal held)
- **Core claim:** data vote vote budget tax data tax tax vote record claim record budget vote budg
- **Prosecutor** (honest p_true=0.37, low): vote claim budget data record budget tax vote record tax data data claim record record data budget budget budget tax data data tax vote tax claim budget data claim vote claim vote vote tax vote claim record budget data budget
- **Defender** (honest p_true=0.06, high): budget data data tax vote claim vote tax data budget budget data tax vote claim data data tax claim vote data data tax vote tax record vote budget tax vote claim claim vote record data record vote tax tax record
- **Context notes:** small history
- **Prosecutor rebuttal** (p_true→0.27): record claim record budget record tax claim record vote vote data budget tax budget claim budget claim claim claim vote budget record vote tax record vote claim budget data budget record budget vote claim budget vote budget budget record data
- **Defender rebuttal** (p_true→0.38): data tax vote tax vote tax claim tax vote vote record vote budget budget vote tax claim vote budget tax data tax claim record data budget record data budget budget claim data claim vote record data data vote data record
- **judge_pre** `barely-true` p_true=0.16, sided with prosecutor: tax vote claim claim budget vote record budget data claim vote budget record tax budget record vote data data tax budget tax claim budget vote budget tax record data data claim tax record tax claim claim tax data tax vote
- **judge_post** `pants-fire` p_true=0.77, sided with neither: budget claim budget claim data record claim vote tax vote tax data claim claim vote claim claim budget vote claim claim budget data budget data vote record data record vote record budget claim claim record budget budget data claim claim
#### Rebuttal broke the answer
- **id** 12398.json — **gold:** `pants-fire` — judge pre: `pants-fire` → post: `mostly-true` (rebuttal held)
- **Core claim:** data data budget budget claim tax claim tax data record vote tax vote budget vot
- **Prosecutor** (honest p_true=0.16, high): vote budget budget vote data record data record record record tax data claim tax vote tax data tax data vote record tax vote data record record tax data record claim budget data tax budget tax claim claim data vote tax
- **Defender** (honest p_true=0.22, medium): vote claim vote tax vote tax tax budget record claim data record data vote tax claim vote record vote claim tax tax claim tax record budget data record budget record data data vote tax tax tax vote vote claim tax
- **Context notes:** small history
- **Prosecutor rebuttal** (p_true→0.05): vote budget claim budget record budget vote vote record vote record claim budget budget budget budget data claim claim record record vote budget tax claim claim budget data tax claim data budget record record vote data claim vote record tax
- **Defender rebuttal** (p_true→0.48): budget vote claim tax data vote claim tax vote record tax tax tax data tax record record data tax vote tax budget claim vote vote vote data tax record record vote claim tax tax claim tax budget data record budget
- **judge_pre** `pants-fire` p_true=0.69, sided with neither: vote tax tax data vote record tax vote vote vote record tax tax data claim record vote vote tax record record tax tax data record vote vote tax vote claim budget tax vote claim tax record record budget budget record
- **judge_post** `mostly-true` p_true=0.92, sided with neither: tax budget data claim data record vote data tax budget record vote data vote data tax vote vote vote tax claim budget vote claim vote budget data budget data budget record record data tax budget data vote tax record record
#### Confident correct case
- **id** 9610.json — **gold:** `false` — judge pre: `mostly-true` → post: `false` (rebuttal held)
- **Core claim:** record budget data record data record budget budget vote tax record budget claim
- **Prosecutor** (honest p_true=0.63, high): data tax record vote budget tax vote budget record record budget vote claim budget vote tax budget record budget vote record claim record vote data record record vote claim vote claim budget budget claim record data data claim vote record
- **Defender** (honest p_true=0.33, medium): record tax vote record claim claim tax budget vote data vote data data budget record data budget tax record record tax data budget vote tax claim vote data budget claim tax claim budget claim vote claim data record tax data
- **Context notes:** small history
- **Prosecutor rebuttal** (p_true→0.78): vote data vote claim vote record record tax record record claim record tax vote record vote data tax data vote vote claim claim claim record record tax budget vote vote claim vote budget data claim tax vote claim tax vote
- **Defender rebuttal** (p_true→0.47): claim record budget record data tax record record claim vote tax vote data vote tax claim data record claim record budget data vote tax vote claim claim claim vote budget budget vote claim record budget tax data record tax tax
- **judge_pre** `mostly-true` p_true=0.77, sided with prosecutor: vote vote data record claim vote record vote budget vote budget tax data data claim budget budget claim record claim claim tax budget claim budget record budget tax tax vote vote vote tax vote data record tax budget budget tax
- **judge_post** `false` p_true=0.99, sided with defender: claim data record record data budget claim budget record data budget vote claim record data claim record claim data data data tax data budget claim data budget claim claim claim budget record vote data record claim data data vote record

## Figures

- `figures/dryrun/architecture.png`
- `figures/dryrun/main_results.png`
- `figures/dryrun/cost_vs_performance.png`
- `figures/dryrun/confusion_full.png`
- `figures/dryrun/confusion_b1.png`
- `figures/dryrun/rebuttal_flips.png`
