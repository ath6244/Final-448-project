# Fact-Check Courtroom — results (main)

- **Model:** `gpt-4o-mini`  
- **Date:** 2026-12-02  
- **Sample:** 300 LIAR test statements, gold counts {'pants-fire': 50, 'false': 50, 'barely-true': 50, 'half-true': 50, 'mostly-true': 50, 'true': 50} (seed 42)  
- **Total API spend (all calls ever made into this cache, incl. pilots):** $1.1086 over 8748 calls  
- **Bootstrap:** 10000 resamples, seed 0; paired tests vs F_full, Holm-corrected within each test family (7 comparisons).
- **Token-matched k for B2:** k = **12** (B2 mean tokens/stmt 4932 vs F_full 4995; k available up to 12)
- Speaker credit history is leakage-corrected everywhere (see `results/leakage_check.txt`). B1/B2 receive exactly the metadata text the Context Analyst receives.

## Performance (point estimate [95% bootstrap CI])

| condition | acc 6-way | macro-F1 6-way | macro-F1 binary | macro-F1 binary-sens | acc binary | ordinal MAE | QWK |
|---|---|---|---|---|---|---|---|
| B0_single | 0.277 [0.227, 0.330] | 0.255 [0.203, 0.305] | 0.638 [0.582, 0.692] | 0.644 [0.583, 0.701] | 0.643 | 1.373 [1.237, 1.513] | 0.318 [0.218, 0.415] |
| B1_single_meta | 0.250 [0.200, 0.300] | 0.232 [0.183, 0.280] | 0.641 [0.585, 0.693] | 0.632 [0.571, 0.688] | 0.643 | 1.353 [1.227, 1.487] | 0.370 [0.270, 0.462] |
| B2_vote_meta_k5 | 0.253 [0.203, 0.303] | 0.233 [0.184, 0.280] | 0.621 [0.565, 0.674] | 0.642 [0.582, 0.698] | 0.623 | 1.373 [1.243, 1.507] | 0.341 [0.240, 0.439] |
| B2_vote_meta_kmatched | 0.277 [0.227, 0.330] | 0.257 [0.206, 0.306] | 0.648 [0.592, 0.700] | 0.649 [0.589, 0.706] | 0.650 | 1.303 [1.173, 1.437] | 0.387 [0.287, 0.480] |
| F_full | 0.223 [0.177, 0.273] | 0.190 [0.148, 0.234] | 0.630 [0.574, 0.685] | 0.582 [0.520, 0.642] | 0.633 | 1.350 [1.233, 1.473] | 0.322 [0.230, 0.412] |
| A1_no_context | 0.227 [0.180, 0.277] | 0.199 [0.155, 0.242] | 0.643 [0.587, 0.697] | 0.614 [0.553, 0.670] | 0.643 | 1.340 [1.217, 1.470] | 0.326 [0.223, 0.423] |
| A2_no_rebuttal | 0.237 [0.190, 0.287] | 0.201 [0.157, 0.244] | 0.638 [0.583, 0.692] | 0.602 [0.540, 0.661] | 0.640 | 1.337 [1.217, 1.463] | 0.334 [0.239, 0.425] |
| P_memorization | 0.290 [0.240, 0.340] | 0.281 [0.228, 0.330] | 0.637 [0.582, 0.689] | 0.647 [0.586, 0.704] | 0.640 | 1.320 [1.187, 1.460] | 0.376 [0.275, 0.469] |

## Cost and reliability (per statement; cached calls counted at original token cost)

| condition | in tok/stmt | out tok/stmt | total tok/stmt | $ / stmt | latency s (critical path) | JSON fallbacks |
|---|---|---|---|---|---|---|
| B0_single | 304 | 20 | 324 | 0.000058 | 0.73 | 0 |
| B1_single_meta | 391 | 20 | 411 | 0.000071 | 0.76 | 0 |
| B2_vote_meta_k5 | 1954 | 101 | 2055 | 0.000354 | 1.03 | 0 |
| B2_vote_meta_kmatched | 4690 | 243 | 4932 | 0.000849 | 1.18 | 0 |
| F_full | 3845 | 1149 | 4995 | 0.001266 | 11.03 | 0 |
| A1_no_context | 3165 | 1044 | 4209 | 0.001101 | 10.93 | 0 |
| A2_no_rebuttal | 2368 | 892 | 3260 | 0.000890 | 8.92 | 0 |
| P_memorization | 234 | 10 | 244 | 0.000041 | 0.64 | 0 |

## Paired comparisons: F_full minus other condition

Δ > 0 means F_full is better. p boot = two-sided paired bootstrap on the macro-F1 difference; McNemar = exact test on per-statement correctness. Holm-adjusted p in parentheses.

| F_full vs | Δ macro-F1 6-way [95% CI] | p boot (Holm) | Δ macro-F1 binary [95% CI] | p boot (Holm)  | McNemar 6-way acc p (Holm); F-only/other-only correct | McNemar binary acc p (Holm) |
|---|---|---|---|---|---|---|
| B0_single | -0.066 [-0.125, -0.007] | 0.0278 (0.1416) | -0.008 [-0.064, 0.049] | 0.7772 (1.0000) | 0.0805 (0.4830); 29/45 | 0.8099 (1.0000) |
| B1_single_meta | -0.042 [-0.099, 0.015] | 0.1548 (0.5640) | -0.011 [-0.064, 0.042] | 0.6882 (1.0000) | 0.4096 (1.0000); 32/40 | 0.8043 (1.0000) |
| B2_vote_meta_k5 | -0.043 [-0.099, 0.014] | 0.1410 (0.5640) | 0.009 [-0.047, 0.064] | 0.7496 (1.0000) | 0.3557 (1.0000); 33/42 | 0.8099 (1.0000) |
| B2_vote_meta_kmatched | -0.067 [-0.126, -0.009] | 0.0236 (0.1416) | -0.018 [-0.073, 0.037] | 0.5172 (1.0000) | 0.0846 (0.4830); 30/46 | 0.6254 (1.0000) |
| A1_no_context | -0.009 [-0.046, 0.027] | 0.6284 (0.9860) | -0.014 [-0.050, 0.023] | 0.4610 (1.0000) | 1.0000 (1.0000); 19/20 | 0.7201 (1.0000) |
| A2_no_rebuttal | -0.011 [-0.041, 0.019] | 0.4930 (0.9860) | -0.008 [-0.035, 0.018] | 0.5244 (1.0000) | 0.5716 (1.0000); 12/16 | 0.8036 (1.0000) |
| P_memorization | -0.091 [-0.145, -0.036] | 0.0006 (0.0042) | -0.007 [-0.067, 0.051] | 0.8238 (1.0000) | 0.0308 (0.2155); 29/49 | 0.9076 (1.0000) |

### Significance in plain words (α = 0.05, Holm-adjusted)

- **F_full vs B0_single** (6-way ΔF1 = -0.066, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B1_single_meta** (6-way ΔF1 = -0.042, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_k5** (6-way ΔF1 = -0.043, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_kmatched** (6-way ΔF1 = -0.067, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A1_no_context** (6-way ΔF1 = -0.009, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A2_no_rebuttal** (6-way ΔF1 = -0.011, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs P_memorization** (6-way ΔF1 = -0.091, F_full worse): significant after Holm on 6-way macro-F1; **NOT significant** on binary macro-F1, 6-way accuracy, binary accuracy.

## Debate dynamics (F_full run)

- Rebuttal skip rate: **4.0%** (12/300); A1 (no context) skip rate: 4.0%
- Judge flips pre→post rebuttal, 6-way label: unchanged: 247, wrong->right: 12, right->wrong: 16, wrong->wrong: 25
- Judge flips pre→post rebuttal, binary label: unchanged: 284, wrong->right: 7, right->wrong: 9, wrong->wrong: 0
- Judge (post) found more convincing: {'prosecutor': 165, 'neither': 73, 'defender': 62}; sided with the truth-aligned side (defender if gold is TRUE-binary, else prosecutor): post 49.0%, pre 53.3%
- Prosecutor/defender honest p_true on the 288 debated statements: mean |gap| before 0.294 → after 0.281; same side of 0.5 before 32.6% → after 33.7%

## Calibration (binary p_true = P(half-true or better))

| condition | ECE (10 bins, binary p_true) | mean p_true | share gold TRUE |
|---|---|---|---|
| F_full | 0.177 | 0.353 | 0.500 |
| B1_single_meta | 0.141 | 0.395 | 0.500 |
| A2_no_rebuttal | 0.158 | 0.362 | 0.500 |
| B2_vote_meta_kmatched | 0.126 | 0.406 | 0.500 |
| A1_no_context | 0.113 | 0.453 | 0.500 |

## Example transcripts (truncated)

#### Rebuttal fixed the answer
- **id** 11443.json — **gold:** `false` — judge pre: `half-true` → post: `false` (rebuttal held)
- **Core claim:** The speaker did not play a role in bringing the company to Rhode Island and was only responsible for handling legislation related to the company.
- **Prosecutor** (honest p_true=0.30, medium): The speaker's claim that they did not play a role in bringing the company to Rhode Island contradicts evidence suggesting otherwise. Various government officials and documents indicate that the speaker was involved in discussions and negotiations that contributed to the company's relocation. Additionally, the assertion that their responsibilitie...
- **Defender** (honest p_true=0.60, medium): The speaker's assertion that they did not play a role in bringing the company to Rhode Island can be supported by the notion that government roles are often divided among various officials. It is common for one individual to focus on legislative matters while others handle negotiations or recruitment. If the speaker was explicitly tasked with le...
- **Context notes:** The speaker has a very limited record, with only one previous rating. This makes the estimate less reliable.
- **Prosecutor rebuttal** (p_true→0.20): While it's true that government roles can be divided, the evidence indicates that the speaker was involved in discussions that led to the company's relocation. Their claim of limited involvement does not align with the broader context of their rol...
- **Defender rebuttal** (p_true→0.70): While your argument highlights potential contradictions, it is essential to recognize that government roles are often specialized. The speaker's focus on legislation does not inherently imply involvement in recruitment or negotiations. If their su...
- **judge_pre** `half-true` p_true=0.50, sided with prosecutor: The speaker's statement contains elements of truth regarding their legislative responsibilities but overlooks evidence indicating their involvement in negotiations related to the company's relocation. The division of roles in government is a valid point, yet the context suggests a more complex involvement than the speaker admits.
- **judge_post** `false` p_true=0.20, sided with prosecutor: The prosecutor's argument highlights evidence that contradicts the speaker's claim of no involvement in bringing the company to Rhode Island. While the defender emphasizes the division of responsibilities, the broader context indicates that the speaker's role was more significant than stated. The lack of definitive evidence supporting the speake...
#### Rebuttal broke the answer
- **id** 9200.json — **gold:** `false` — judge pre: `false` → post: `barely-true` (rebuttal held)
- **Core claim:** Eighty percent of Wall Street executives and their spouses donations go to Democrats.
- **Prosecutor** (honest p_true=0.30, medium): The claim that 'Eighty percent of Wall Street executives and their spouses donations go to Democrats' is misleading. While it may be true that a significant portion of donations from Wall Street executives leans Democratic, the figure of eighty percent lacks context and specificity. Without clear definitions of who qualifies as a 'Wall Street ex...
- **Defender** (honest p_true=0.40, medium): The statement that 'Eighty percent of Wall Street executives and their spouses donations go to Democrats' reflects a trend observed in political donations, where a significant portion of contributions from financial sector executives tends to favor Democratic candidates. While the exact percentage may vary depending on the election cycle and spe...
- **Context notes:** The speaker has a limited record, with a high proportion of false ratings. This suggests a tendency towards inaccuracy, but individual statements may vary.
- **Prosecutor rebuttal** (p_true→0.20): While there may be a trend of Wall Street donations leaning Democratic, the claim of 'eighty percent' lacks necessary context and specificity. Without clear definitions and time frames, such a broad statement oversimplifies the complex landscape o...
- **Defender rebuttal** (p_true→0.70): While the exact percentage may vary, the overall trend of Wall Street executives favoring Democratic donations is well-documented. The lack of specificity regarding definitions or time frames does not negate the substantial support for Democrats f...
- **judge_pre** `false` p_true=0.10, sided with prosecutor: The claim lacks clarity on who qualifies as 'Wall Street executives' and does not specify the time frame for the donations. While it is true that Wall Street donations often lean Democratic, the exact figure of eighty percent is misleading and oversimplifies the complexities of political donations, which can vary significantly based on numerous ...
- **judge_post** `barely-true` p_true=0.30, sided with prosecutor: While it is true that Wall Street donations tend to lean Democratic, the specific figure of eighty percent is not substantiated and lacks clarity regarding definitions and time frames. The claim oversimplifies the complex nature of political donations and may mislead without additional context.
#### Confident correct case
- **id** 12873.json — **gold:** `pants-fire` — judge pre: `pants-fire` → post: `pants-fire` (rebuttal skipped)
- **Core claim:** In the 2012 election, St. Lucie County had more votes cast than registered voters, and Palm Beach County had a 141 percent voter turnout.
- **Prosecutor** (honest p_true=0.20, high): The claim that St. Lucie County had more votes cast than registered voters is misleading, as this would indicate an impossible scenario where individuals voted multiple times or non-registered individuals voted. Additionally, a reported 141 percent turnout in Palm Beach County is mathematically impossible, as turnout cannot exceed 100 percent. T...
- **Defender** (honest p_true=0.10, high): The claim that St. Lucie County had more votes cast than registered voters is likely based on a misunderstanding or misrepresentation of voter turnout data. Voter turnout exceeding 100% is mathematically impossible unless there are irregularities such as double counting or errors in registration data. In the case of Palm Beach County, a reported...
- **Context notes:** The speaker has a high rate of inaccurate statements, particularly 'pants-fire.' This estimate may be unreliable due to the limited context and the nature of viral images.
- **judge_pre** `pants-fire` p_true=0.00, sided with prosecutor: The assertion that St. Lucie County had more votes than registered voters and that Palm Beach County had a 141% turnout is fundamentally flawed. Voter turnout cannot exceed 100%, and claims of more votes than registered voters imply serious electoral misconduct. Official election results do not support these figures, making the claim not only in...

## Figures

- `figures/architecture.png`
- `figures/main_results.png`
- `figures/cost_vs_performance.png`
- `figures/confusion_full.png`
- `figures/confusion_b1.png`
- `figures/rebuttal_flips.png`
