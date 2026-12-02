# Prompt development log (valid split only — data/valid_30.csv, 5 per label)

The test sample was never used for prompt changes. Snapshots of every prompt version are in this folder;
full diagnostics are in `diagnostics.txt`.

- **v0** (original). Pilot on 6 test statements and valid_30 showed: (a) judge collapses to half-true and never
  outputs pants-fire / mostly-true / true; (b) prosecutor/defender "honest" p_true tracked the assigned side
  (prosecutor ~0.21, defender ~0.80, sd 0.07, binary accuracy 0.50), so the skip rule never fired.
- **v1**. Advocates and rebuttals give a neutral `honest_assessment` + p_true BEFORE arguing; shared label block
  (used by every label-producing condition) gains "use the whole scale, do not default to the middle"; judge told
  that assigned debaters always find a counter-argument. Advocate honesty improved (defender binary acc 0.70,
  |P-D| gap 0.59 -> 0.33); judge still never output mostly-true/true.
- **v2 (frozen)**. Judge writes `own_assessment` of the core claim before the label.

| version | judge pre acc6 / acc2 | judge post acc6 / acc2 | B1 acc6 / acc2 |
|---|---|---|---|
| v0 | 0.167 / 0.633 | 0.133 / 0.567 | 0.267 / 0.667 |
| v1 | 0.200 / 0.633 | 0.100 / 0.533 | 0.333 / 0.633 |
| v2 | 0.367 / 0.733 | 0.233 / 0.633 | 0.333 / 0.633 |

n = 30, so these differences are noisy; iteration stopped at v2 to avoid overfitting the dev set.
