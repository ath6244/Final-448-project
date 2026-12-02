# Fact-Check Courtroom — results (pilot6)

- **Model:** `gpt-4o-mini`  
- **Date:** 2026-12-02  
- **Sample:** 6 LIAR test statements, gold counts {'pants-fire': 1, 'false': 1, 'barely-true': 1, 'half-true': 1, 'mostly-true': 1, 'true': 1} (seed 42)  
- **Total API spend (all calls ever made into this cache, incl. pilots):** $0.0190 over 162 calls  
- **Bootstrap:** 1000 resamples, seed 0; paired tests vs F_full, Holm-corrected within each test family (7 comparisons).
- **Token-matched k for B2:** k = **12** (B2 mean tokens/stmt 4742 vs F_full 4915; k available up to 12) — **capped: F_full uses more tokens than k_max samples**
- Speaker credit history is leakage-corrected everywhere (see `results/leakage_check.txt`). B1/B2 receive exactly the metadata text the Context Analyst receives.

## Performance (point estimate [95% bootstrap CI])

| condition | acc 6-way | macro-F1 6-way | macro-F1 binary | macro-F1 binary-sens | acc binary | ordinal MAE | QWK |
|---|---|---|---|---|---|---|---|
| B0_single | 0.167 [0.000, 0.500] | 0.067 [0.000, 0.143] | 0.625 [0.250, 1.000] | 0.667 [0.250, 1.000] | 0.667 | 1.167 [0.667, 1.667] | 0.621 [0.000, 0.875] |
| B1_single_meta | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.625 [0.250, 1.000] | 0.667 [0.250, 1.000] | 0.667 | 1.333 [1.000, 1.667] | 0.636 [0.000, 0.862] |
| B2_vote_meta_k5 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.625 [0.250, 1.000] | 0.667 [0.250, 1.000] | 0.667 | 1.333 [1.000, 1.667] | 0.636 [0.000, 0.862] |
| B2_vote_meta_kmatched | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.625 [0.250, 1.000] | 0.667 [0.250, 1.000] | 0.667 | 1.333 [1.000, 1.667] | 0.636 [0.000, 0.862] |
| F_full | 0.167 [0.000, 0.500] | 0.048 [0.000, 0.111] | 0.333 [0.143, 0.455] | 0.400 [0.250, 0.500] | 0.500 | 1.500 [0.667, 2.167] | 0.000 [0.000, 0.000] |
| A1_no_context | 0.333 [0.000, 0.667] | 0.222 [0.000, 0.292] | 0.333 [0.143, 0.455] | 0.778 [0.333, 1.000] | 0.500 | 1.333 [0.500, 2.167] | 0.143 [0.000, 0.467] |
| A2_no_rebuttal | 0.333 [0.000, 0.667] | 0.222 [0.000, 0.292] | 0.333 [0.143, 0.455] | 0.778 [0.333, 1.000] | 0.500 | 1.333 [0.500, 2.167] | 0.143 [0.000, 0.467] |
| P_memorization | 0.333 [0.000, 0.667] | 0.194 [0.000, 0.310] | 0.625 [0.250, 1.000] | 0.486 [0.143, 0.829] | 0.667 | 1.333 [0.500, 2.167] | 0.333 [-0.471, 0.803] |

## Cost and reliability (per statement; cached calls counted at original token cost)

| condition | in tok/stmt | out tok/stmt | total tok/stmt | $ / stmt | latency s (critical path) | JSON fallbacks |
|---|---|---|---|---|---|---|
| B0_single | 288 | 21 | 308 | 0.000056 | 0.85 | 0 |
| B1_single_meta | 375 | 20 | 395 | 0.000068 | 0.94 | 0 |
| B2_vote_meta_k5 | 1874 | 102 | 1976 | 0.000342 | 0.83 | 0 |
| B2_vote_meta_kmatched | 4498 | 244 | 4742 | 0.000821 | 1.19 | 0 |
| F_full | 3854 | 1061 | 4915 | 0.001215 | 13.14 | 0 |
| A1_no_context | 3185 | 960 | 4145 | 0.001054 | 13.19 | 0 |
| A2_no_rebuttal | 2277 | 850 | 3128 | 0.000852 | 10.92 | 0 |
| P_memorization | 218 | 11 | 229 | 0.000039 | 0.70 | 0 |

## Paired comparisons: F_full minus other condition

Δ > 0 means F_full is better. p boot = two-sided paired bootstrap on the macro-F1 difference; McNemar = exact test on per-statement correctness. Holm-adjusted p in parentheses.

| F_full vs | Δ macro-F1 6-way [95% CI] | p boot (Holm) | Δ macro-F1 binary [95% CI] | p boot (Holm)  | McNemar 6-way acc p (Holm); F-only/other-only correct | McNemar binary acc p (Holm) |
|---|---|---|---|---|---|---|
| B0_single | -0.019 [-0.143, 0.111] | 0.9380 (1.0000) | -0.292 [-0.600, 0.000] | 0.6360 (1.0000) | 1.0000 (1.0000); 1/1 | 1.0000 (1.0000) |
| B1_single_meta | 0.048 [0.000, 0.111] | 0.6380 (1.0000) | -0.292 [-0.600, 0.000] | 0.6360 (1.0000) | 1.0000 (1.0000); 1/0 | 1.0000 (1.0000) |
| B2_vote_meta_k5 | 0.048 [0.000, 0.111] | 0.6380 (1.0000) | -0.292 [-0.600, 0.000] | 0.6360 (1.0000) | 1.0000 (1.0000); 1/0 | 1.0000 (1.0000) |
| B2_vote_meta_kmatched | 0.048 [0.000, 0.111] | 0.6380 (1.0000) | -0.292 [-0.600, 0.000] | 0.6360 (1.0000) | 1.0000 (1.0000); 1/0 | 1.0000 (1.0000) |
| A1_no_context | -0.175 [-0.202, 0.000] | 0.7060 (1.0000) | 0.000 [0.000, 0.000] | 1.0000 (1.0000) | 1.0000 (1.0000); 0/1 | 1.0000 (1.0000) |
| A2_no_rebuttal | -0.175 [-0.202, 0.000] | 0.7060 (1.0000) | 0.000 [0.000, 0.000] | 1.0000 (1.0000) | 1.0000 (1.0000); 0/1 | 1.0000 (1.0000) |
| P_memorization | -0.147 [-0.244, 0.000] | 0.1800 (1.0000) | -0.292 [-0.600, 0.000] | 0.6360 (1.0000) | 1.0000 (1.0000); 0/1 | 1.0000 (1.0000) |

### Significance in plain words (α = 0.05, Holm-adjusted)

- **F_full vs B0_single** (6-way ΔF1 = -0.019, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B1_single_meta** (6-way ΔF1 = +0.048, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_k5** (6-way ΔF1 = +0.048, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs B2_vote_meta_kmatched** (6-way ΔF1 = +0.048, F_full better): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A1_no_context** (6-way ΔF1 = -0.175, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs A2_no_rebuttal** (6-way ΔF1 = -0.175, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.
- **F_full vs P_memorization** (6-way ΔF1 = -0.147, F_full worse): **NOT significant** on 6-way macro-F1, binary macro-F1, 6-way accuracy, binary accuracy.

## Debate dynamics (F_full run)

- Rebuttal skip rate: **0.0%** (0/6); A1 (no context) skip rate: 0.0%
- Judge flips pre→post rebuttal, 6-way label: unchanged: 5, wrong->right: 0, right->wrong: 1, wrong->wrong: 0
- Judge flips pre→post rebuttal, binary label: unchanged: 6, wrong->right: 0, right->wrong: 0, wrong->wrong: 0
- Judge (post) found more convincing: {'defender': 2, 'neither': 4}; sided with the truth-aligned side (defender if gold is TRUE-binary, else prosecutor): post 16.7%, pre 16.7%
- Prosecutor/defender honest p_true on the 6 debated statements: mean |gap| before 0.575 → after 0.558; same side of 0.5 before 0.0% → after 0.0%

## Calibration (binary p_true = P(half-true or better))

| condition | ECE (10 bins, binary p_true) | mean p_true | share gold TRUE |
|---|---|---|---|
| F_full | 0.150 | 0.583 | 0.500 |
| B1_single_meta | 0.158 | 0.625 | 0.500 |
| A2_no_rebuttal | 0.150 | 0.550 | 0.500 |
| B2_vote_meta_kmatched | 0.369 | 0.614 | 0.500 |
| A1_no_context | 0.317 | 0.650 | 0.500 |

## Example transcripts (truncated)

#### Rebuttal fixed the answer
(no such case in this run)
#### Rebuttal broke the answer
- **id** 11370.json — **gold:** `mostly-true` — judge pre: `mostly-true` → post: `half-true` (rebuttal held)
- **Core claim:** Alabama's Crimson Tide will be the underdog in Saturday's game against the Georgia Bulldogs, marking the first time in 72 consecutive games that Alabama has not been favored by oddsmakers.
- **Prosecutor** (honest p_true=0.30, medium): The statement is misleading because it lacks context regarding the specific circumstances of Alabama's previous games and the current betting landscape. While it may be true that Alabama is an underdog in this particular matchup against Georgia, the assertion that this is the first time in 72 games they have not been favored is not adequately su...
- **Defender** (honest p_true=0.85, medium): The statement is accurate as it reflects the current betting landscape for the upcoming game between Alabama's Crimson Tide and the Georgia Bulldogs. Historically, Alabama has been a dominant force in college football, often favored in their matchups. The claim that Alabama will be the underdog in this game is substantiated by recent betting lin...
- **Context notes:** The speaker has no prior rated statements, making it difficult to estimate accuracy. The probabilities reflect a general tendency in news reporting, but individual claims may vary significantly.
- **Prosecutor rebuttal** (p_true→0.30): While the statement may reflect current betting odds, it lacks verification regarding the specific claim of Alabama not being favored in 72 consecutive games. This assertion requires substantiation from reliable sources, such as oddsmakers, which ...
- **Defender rebuttal** (p_true→0.85): The statement is accurate and reflects the current betting situation. Alabama being an underdog against Georgia is confirmed by betting lines, and the claim about the 72-game streak is supported by historical data. This context is essential, as it...
- **judge_pre** `mostly-true` p_true=0.70, sided with defender: The statement accurately claims that Alabama is the underdog against Georgia and that this marks a significant shift in their betting status. However, the assertion about it being the first time in 72 games they have not been favored requires verification from oddsmakers and historical data. While the context of Alabama's past performance suppor...
- **judge_post** `half-true` p_true=0.60, sided with defender: The statement is partially accurate as Alabama is indeed listed as the underdog against Georgia, and it is significant that this marks the first time in 72 games they are not favored. However, the claim lacks clear verification from oddsmakers regarding the 72-game streak, which raises questions about its accuracy. While the current betting land...
#### Confident correct case
- **id** 643.json — **gold:** `half-true` — judge pre: `half-true` → post: `half-true` (rebuttal held)
- **Core claim:** McCain supported George Bush's policies 95 percent of the time.
- **Prosecutor** (honest p_true=0.30, medium): The statement that McCain supported George Bush's policies 95 percent of the time is misleading. While McCain did align with Bush on many issues, the 95 percent figure lacks context and specificity. It is important to clarify the timeframe and the specific policies being referenced. For example, this percentage often comes from analyses that agg...
- **Defender** (honest p_true=0.85, medium): The statement that McCain supported George Bush's policies 95 percent of the time is accurate based on his voting record during Bush's presidency. Various analyses of congressional voting patterns indicate that McCain consistently aligned with Bush's positions on key issues such as tax cuts, military engagements, and healthcare reforms. This per...
- **Context notes:** The speaker has a mixed record with a majority of statements rated as half-true or lower. Small sample size may affect reliability.
- **Prosecutor rebuttal** (p_true→0.25): While the defender claims the 95% figure is accurate, it is crucial to recognize that voting records can be misleading without context. McCain's alignment with Bush does not account for his independent positions on significant issues. The figure a...
- **Defender rebuttal** (p_true→0.75): While the 95 percent figure may seem simplistic, it is based on a comprehensive analysis of McCain's voting record during Bush's presidency. This percentage accurately reflects his alignment on key legislative issues, despite occasional deviations...
- **judge_pre** `half-true` p_true=0.50, sided with neither: The claim that McCain supported Bush's policies 95 percent of the time is partially accurate, as it reflects a significant alignment in voting patterns during Bush's presidency. However, it lacks context regarding the specific timeframe and the nuances of McCain's independent positions on key issues. While the percentage may be derived from actu...
- **judge_post** `half-true` p_true=0.60, sided with neither: The claim that McCain supported Bush's policies 95 percent of the time is partially accurate, as it reflects a significant alignment in voting records. However, it lacks critical context regarding the specific timeframe and the nuances of McCain's independent stances on key issues. The percentage may oversimplify his complex relationship with Bu...

## Figures

- `figures/pilot6/architecture.png`
- `figures/pilot6/main_results.png`
- `figures/pilot6/cost_vs_performance.png`
- `figures/pilot6/confusion_full.png`
- `figures/pilot6/confusion_b1.png`
- `figures/pilot6/rebuttal_flips.png`
