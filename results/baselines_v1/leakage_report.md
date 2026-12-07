## Splits

| split | dialogues | fraud | legit | legit_hard |
|---|---|---|---|---|
| train | 1585 | 639 | 476 | 470 |
| dev | 799 | 320 | 240 | 239 |
| test | 796 | 317 | 239 | 240 |
| test_unseen_family | 797 | 318 | 239 | 240 |

Group unit: story = (label, domain, scenario_id). Stratification: (label, domain). Seed 13. 288 stories. Held-out families (all their dialogues form `test_unseen_family`): extortion_threat, payment_app_support, romance_scam.

## Leakage report

| grouping level | groups | groups in 2+ splits | note |
|---|---|---|---|
| story | 360 | 0 | controlled |
| cell | 1638 | 0 | controlled |
| scenario_id | 360 | 0 | controlled |
| domain | 15 | 12 | shared by train/dev/test by design (unseen families excluded) |

Controlled group overlap is zero: **True**.

The corpus' own `split` field (taxonomy rule, not used for training here) has story overlap 0 and cell overlap 0.

Near-duplicates (word 2-gram Jaccard >= 0.50): 0 pairs in total, 0 within a split, 0 across splits (max cross-split Jaccard 0.00).

| split | dialogues | with a near-duplicate in train | rate |
|---|---|---|---|
| dev | 799 | 0 | 0.00% |
| test | 796 | 0 | 0.00% |
| test_unseen_family | 797 | 0 | 0.00% |

Near-duplicates (word 2-gram Jaccard >= 0.70): 0 pairs in total, 0 within a split, 0 across splits (max cross-split Jaccard 0.00).

| split | dialogues | with a near-duplicate in train | rate |
|---|---|---|---|
| dev | 799 | 0 | 0.00% |
| test | 796 | 0 | 0.00% |
| test_unseen_family | 797 | 0 | 0.00% |

Fictional names come from small fixed pools, so they are not a controlled group. Share of test dialogues whose value also occurs in train: caller_name 98%; callee_name 97%; org_name 100%.
