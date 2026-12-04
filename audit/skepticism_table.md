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

Gold: 50% binary TRUE (150/300); 50 per label. p_true = P(half-true or better); P_memorization outputs no p_true.

| Paired comparison (binary prediction) | F says FALSE, other TRUE | F says TRUE, other FALSE | exact two-sided p |
|---|---|---|---|
| F_full vs B1_single_meta | 35 | 30 | 0.620 |
| F_full vs B2_vote_meta_kmatched | 36 | 31 | 0.625 |
| F_full vs B0_single | 31 | 38 | 0.470 |
| F_full vs A1_no_context | 30 | 1 | 0.000 |
| F_full vs A2_no_rebuttal | 12 | 4 | 0.077 |

Mean binary p_true, F_full − B1: -0.041 (95% bootstrap CI -0.069 to -0.014)
