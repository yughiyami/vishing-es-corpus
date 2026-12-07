# Baseline results (generated; see BASELINES.md for protocol and caveats)

3977 dialogues. Recipes run: R0, R1, R2, R3, R4.

## Splits

| split | dialogues | fraud | legit | legit_hard |
|---|---|---|---|---|
| train | 1585 | 639 | 476 | 470 |
| dev | 799 | 320 | 240 | 239 |
| test | 796 | 317 | 239 | 240 |
| test_unseen_family | 797 | 318 | 239 | 240 |

Group unit: story = (label, domain, scenario_id). Stratification: (label, domain). Seed 13. 288 stories. Held-out families (all their dialogues form `test_unseen_family`): extortion_threat, payment_app_support, romance_scam.

## Main results (fraud vs not-fraud; 95% percentile bootstrap CIs, 1000 resamples of dialogues, seed 13)

### test (seen families): 796 dialogues (317 fraud, 239 legit, 240 legit_hard)

| recipe | Precision | Recall | F1 (fraud) | Macro-F1 | FPR legit | FPR legit_hard | AUROC |
|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.376 [0.363, 0.389] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] |
| R1 keyword rule (train log-odds lexicon) | 0.880 [0.842, 0.915] | 0.833 [0.790, 0.872] | 0.856 [0.824, 0.885] | 0.882 [0.857, 0.905] | 0.059 [0.032, 0.093] | 0.092 [0.055, 0.130] | 0.899 [0.876, 0.920] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.994 [0.983, 1.000] | 0.978 [0.961, 0.993] | 0.986 [0.975, 0.995] | 0.988 [0.980, 0.996] | 0.000 [0.000, 0.000] | 0.008 [0.000, 0.021] | 1.000 [0.999, 1.000] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.981 [0.965, 0.994] | 0.984 [0.969, 0.997] | 0.983 [0.971, 0.992] | 0.986 [0.976, 0.993] | 0.004 [0.000, 0.014] | 0.021 [0.004, 0.041] | 0.999 [0.999, 1.000] |
| R4 frozen multilingual embeddings + logistic regression | 0.972 [0.952, 0.987] | 0.968 [0.949, 0.986] | 0.970 [0.956, 0.982] | 0.975 [0.964, 0.985] | 0.021 [0.004, 0.043] | 0.017 [0.004, 0.036] | 0.995 [0.991, 0.997] |

### test_unseen_family (held-out whole families): 797 dialogues (318 fraud, 239 legit, 240 legit_hard)

| recipe | Precision | Recall | F1 (fraud) | Macro-F1 | FPR legit | FPR legit_hard | AUROC |
|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.375 [0.362, 0.389] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.500 [0.500, 0.500] |
| R1 keyword rule (train log-odds lexicon) | 0.677 [0.623, 0.725] | 0.717 [0.667, 0.767] | 0.696 [0.655, 0.734] | 0.742 [0.711, 0.771] | 0.113 [0.074, 0.153] | 0.342 [0.289, 0.406] | 0.790 [0.759, 0.820] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.994 [0.984, 1.000] | 0.984 [0.969, 0.997] | 0.989 [0.980, 0.996] | 0.991 [0.983, 0.997] | 0.000 [0.000, 0.000] | 0.008 [0.000, 0.022] | 1.000 [0.999, 1.000] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.994 [0.984, 1.000] | 0.981 [0.965, 0.994] | 0.987 [0.978, 0.995] | 0.990 [0.982, 0.996] | 0.000 [0.000, 0.000] | 0.008 [0.000, 0.021] | 1.000 [0.999, 1.000] |
| R4 frozen multilingual embeddings + logistic regression | 0.952 [0.924, 0.975] | 0.931 [0.901, 0.959] | 0.941 [0.920, 0.960] | 0.951 [0.935, 0.967] | 0.025 [0.008, 0.047] | 0.037 [0.016, 0.065] | 0.989 [0.984, 0.994] |

### McNemar exact test between adjacent recipes, test (binary decision correct / wrong)

| pair | only first correct | only second correct | p (two-sided) |
|---|---|---|---|
| R0 vs R1 | 36 | 264 | 5.136e-44 |
| R1 vs R2 | 3 | 83 | 2.742e-21 |
| R2 vs R3 | 6 | 4 | 0.7539 |
| R3 vs R4 | 16 | 8 | 0.1516 |

### McNemar exact test between adjacent recipes, test_unseen_family (binary decision correct / wrong)

| pair | only first correct | only second correct | p (two-sided) |
|---|---|---|---|
| R0 vs R1 | 109 | 228 | 8.304e-11 |
| R1 vs R2 | 2 | 194 | 3.845e-55 |
| R2 vs R3 | 5 | 4 | 1 |
| R3 vs R4 | 34 | 5 | 2.43e-06 |


## Shortcut and leakage probes (refit on the transformed train/dev, scored on the test split)

| recipe | visible input | F1 | Macro-F1 | FPR legit_hard | AUROC |
|---|---|---|---|---|---|
| R1 keyword rule (train log-odds lexicon) | full dialogue (reference) | 0.856 [0.824, 0.885] | 0.882 [0.857, 0.905] | 0.092 [0.055, 0.130] | 0.899 [0.876, 0.920] |
| R1 keyword rule (train log-odds lexicon) | only the first turn (whoever speaks) | 0.570 [0.534, 0.601] | 0.285 [0.267, 0.301] | 1.000 [1.000, 1.000] | 0.476 [0.440, 0.513] |
| R1 keyword rule (train log-odds lexicon) | only the first caller turn | 0.570 [0.534, 0.601] | 0.285 [0.267, 0.301] | 1.000 [1.000, 1.000] | 0.667 [0.630, 0.700] |
| R1 keyword rule (train log-odds lexicon) | only the callee's turns | 0.719 [0.679, 0.759] | 0.771 [0.742, 0.801] | 0.200 [0.149, 0.255] | 0.793 [0.764, 0.823] |
| R1 keyword rule (train log-odds lexicon) | only the caller's turns | 0.872 [0.843, 0.897] | 0.886 [0.862, 0.906] | 0.212 [0.159, 0.269] | 0.958 [0.943, 0.971] |
| R1 keyword rule (train log-odds lexicon) | numbers (digits and spelled-out) and names masked | 0.853 [0.822, 0.882] | 0.881 [0.857, 0.904] | 0.092 [0.055, 0.130] | 0.896 [0.873, 0.918] |
| R1 keyword rule (train log-odds lexicon) | label shuffle (train and dev labels permuted) | 0.570 [0.534, 0.601] | 0.285 [0.267, 0.301] | 1.000 [1.000, 1.000] | 0.520 [0.488, 0.554] |
| R2 TF-IDF word 1-2gram + logistic regression | full dialogue (reference) | 0.986 [0.975, 0.995] | 0.988 [0.980, 0.996] | 0.008 [0.000, 0.021] | 1.000 [0.999, 1.000] |
| R2 TF-IDF word 1-2gram + logistic regression | only the first turn (whoever speaks) | 0.570 [0.535, 0.602] | 0.287 [0.269, 0.305] | 1.000 [1.000, 1.000] | 0.474 [0.436, 0.515] |
| R2 TF-IDF word 1-2gram + logistic regression | only the first caller turn | 0.659 [0.621, 0.695] | 0.633 [0.598, 0.664] | 0.583 [0.524, 0.645] | 0.789 [0.755, 0.822] |
| R2 TF-IDF word 1-2gram + logistic regression | only the callee's turns | 0.962 [0.947, 0.976] | 0.969 [0.956, 0.980] | 0.050 [0.024, 0.078] | 0.997 [0.994, 0.998] |
| R2 TF-IDF word 1-2gram + logistic regression | only the caller's turns | 0.983 [0.972, 0.992] | 0.986 [0.977, 0.993] | 0.029 [0.012, 0.051] | 0.999 [0.999, 1.000] |
| R2 TF-IDF word 1-2gram + logistic regression | numbers (digits and spelled-out) and names masked | 0.994 [0.987, 0.998] | 0.995 [0.989, 0.999] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| R2 TF-IDF word 1-2gram + logistic regression | label shuffle (train and dev labels permuted) | 0.569 [0.533, 0.603] | 0.297 [0.277, 0.317] | 0.983 [0.965, 0.996] | 0.578 [0.539, 0.617] |
| R3 TF-IDF char 3-5gram + linear SVM | full dialogue (reference) | 0.983 [0.971, 0.992] | 0.986 [0.976, 0.993] | 0.021 [0.004, 0.041] | 0.999 [0.999, 1.000] |
| R3 TF-IDF char 3-5gram + linear SVM | only the first turn (whoever speaks) | 0.570 [0.535, 0.602] | 0.287 [0.269, 0.305] | 1.000 [1.000, 1.000] | 0.505 [0.465, 0.546] |
| R3 TF-IDF char 3-5gram + linear SVM | only the first caller turn | 0.649 [0.611, 0.683] | 0.607 [0.575, 0.641] | 0.629 [0.568, 0.684] | 0.788 [0.756, 0.820] |
| R3 TF-IDF char 3-5gram + linear SVM | only the callee's turns | 0.943 [0.922, 0.961] | 0.953 [0.936, 0.968] | 0.042 [0.019, 0.066] | 0.993 [0.989, 0.996] |
| R3 TF-IDF char 3-5gram + linear SVM | only the caller's turns | 0.978 [0.966, 0.988] | 0.982 [0.971, 0.990] | 0.050 [0.027, 0.081] | 0.999 [0.999, 1.000] |
| R3 TF-IDF char 3-5gram + linear SVM | numbers (digits and spelled-out) and names masked | 0.980 [0.967, 0.989] | 0.983 [0.973, 0.991] | 0.033 [0.013, 0.061] | 1.000 [0.999, 1.000] |
| R3 TF-IDF char 3-5gram + linear SVM | label shuffle (train and dev labels permuted) | 0.573 [0.537, 0.605] | 0.305 [0.283, 0.327] | 0.988 [0.971, 1.000] | 0.545 [0.502, 0.585] |
| R4 frozen multilingual embeddings + logistic regression | full dialogue (reference) | 0.970 [0.956, 0.982] | 0.975 [0.964, 0.985] | 0.017 [0.004, 0.036] | 0.995 [0.991, 0.997] |
| R4 frozen multilingual embeddings + logistic regression | only the first turn (whoever speaks) | 0.569 [0.532, 0.602] | 0.290 [0.272, 0.310] | 1.000 [1.000, 1.000] | 0.505 [0.462, 0.543] |
| R4 frozen multilingual embeddings + logistic regression | only the first caller turn | 0.626 [0.588, 0.662] | 0.588 [0.553, 0.620] | 0.592 [0.532, 0.654] | 0.751 [0.715, 0.786] |
| R4 frozen multilingual embeddings + logistic regression | only the callee's turns | 0.895 [0.868, 0.920] | 0.912 [0.889, 0.931] | 0.104 [0.067, 0.146] | 0.978 [0.969, 0.986] |
| R4 frozen multilingual embeddings + logistic regression | only the caller's turns | 0.963 [0.948, 0.976] | 0.969 [0.957, 0.979] | 0.062 [0.034, 0.096] | 0.996 [0.992, 0.998] |
| R4 frozen multilingual embeddings + logistic regression | numbers (digits and spelled-out) and names masked | 0.962 [0.946, 0.977] | 0.969 [0.955, 0.981] | 0.025 [0.009, 0.047] | 0.996 [0.994, 0.998] |
| R4 frozen multilingual embeddings + logistic regression | label shuffle (train and dev labels permuted) | 0.570 [0.535, 0.602] | 0.291 [0.272, 0.310] | 0.992 [0.979, 1.000] | 0.593 [0.554, 0.630] |

Chance level: AUROC 0.5. The label-shuffle row is the first permutation only; one shuffled model gives each label-correlated word a random but consistent weight, so a single run can sit away from 0.5. The average over all permutations is the sanity check:

| recipe | permutations | AUROC mean [min, max] | mean macro-F1 | mean F1 (fraud) | mean FPR legit_hard |
|---|---|---|---|---|---|
| R1 keyword rule (train log-odds lexicon) | 5 | 0.511 [0.473, 0.551] | 0.285 | 0.570 | 1.000 |
| R2 TF-IDF word 1-2gram + logistic regression | 5 | 0.544 [0.380, 0.795] | 0.298 | 0.570 | 0.986 |
| R3 TF-IDF char 3-5gram + linear SVM | 5 | 0.514 [0.316, 0.802] | 0.304 | 0.560 | 0.976 |
| R4 frozen multilingual embeddings + logistic regression | 5 | 0.522 [0.462, 0.593] | 0.290 | 0.570 | 0.996 |

## Early detection (frozen models, first fraction of the turns of each test dialogue)

### Snapshot F1 (fraud): classify the prefix with the fixed threshold

| recipe | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| R1 keyword rule (train log-odds lexicon) | 0.043 | 0.151 | 0.324 | 0.502 | 0.581 | 0.703 | 0.756 | 0.799 | 0.837 | 0.856 |
| R2 TF-IDF word 1-2gram + logistic regression | 0.000 | 0.135 | 0.402 | 0.620 | 0.769 | 0.892 | 0.945 | 0.975 | 0.984 | 0.986 |
| R3 TF-IDF char 3-5gram + linear SVM | 0.031 | 0.231 | 0.439 | 0.668 | 0.783 | 0.897 | 0.952 | 0.962 | 0.978 | 0.983 |
| R4 frozen multilingual embeddings + logistic regression | 0.198 | 0.403 | 0.548 | 0.681 | 0.764 | 0.854 | 0.890 | 0.926 | 0.960 | 0.970 |

### Snapshot FPR on legit_hard

| recipe | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| R1 keyword rule (train log-odds lexicon) | 0.000 | 0.004 | 0.008 | 0.013 | 0.021 | 0.046 | 0.083 | 0.083 | 0.092 | 0.092 |
| R2 TF-IDF word 1-2gram + logistic regression | 0.000 | 0.000 | 0.004 | 0.004 | 0.013 | 0.004 | 0.008 | 0.017 | 0.008 | 0.008 |
| R3 TF-IDF char 3-5gram + linear SVM | 0.004 | 0.021 | 0.029 | 0.037 | 0.037 | 0.029 | 0.029 | 0.037 | 0.021 | 0.021 |
| R4 frozen multilingual embeddings + logistic regression | 0.058 | 0.033 | 0.067 | 0.067 | 0.087 | 0.087 | 0.108 | 0.108 | 0.046 | 0.017 |

### Cumulative alarm recall: alarm raised at any prefix up to the fraction

| recipe | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| R1 keyword rule (train log-odds lexicon) | 0.022 | 0.082 | 0.196 | 0.341 | 0.423 | 0.571 | 0.666 | 0.735 | 0.801 | 0.833 |
| R2 TF-IDF word 1-2gram + logistic regression | 0.000 | 0.073 | 0.256 | 0.457 | 0.634 | 0.811 | 0.905 | 0.968 | 0.978 | 0.978 |
| R3 TF-IDF char 3-5gram + linear SVM | 0.016 | 0.142 | 0.306 | 0.536 | 0.678 | 0.842 | 0.940 | 0.965 | 0.984 | 0.987 |
| R4 frozen multilingual embeddings + logistic regression | 0.123 | 0.306 | 0.479 | 0.631 | 0.744 | 0.877 | 0.937 | 0.981 | 0.991 | 0.991 |

### Cumulative alarm FPR on legit_hard

| recipe | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 majority class | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| R1 keyword rule (train log-odds lexicon) | 0.000 | 0.004 | 0.008 | 0.013 | 0.021 | 0.046 | 0.083 | 0.083 | 0.092 | 0.092 |
| R2 TF-IDF word 1-2gram + logistic regression | 0.000 | 0.000 | 0.004 | 0.004 | 0.013 | 0.013 | 0.017 | 0.021 | 0.021 | 0.021 |
| R3 TF-IDF char 3-5gram + linear SVM | 0.004 | 0.025 | 0.037 | 0.046 | 0.054 | 0.058 | 0.062 | 0.067 | 0.067 | 0.067 |
| R4 frozen multilingual embeddings + logistic regression | 0.058 | 0.083 | 0.129 | 0.146 | 0.179 | 0.192 | 0.204 | 0.225 | 0.229 | 0.229 |

### Headline fractions with 95% CIs

| recipe | turns seen | snapshot F1 | cumulative recall | cumulative FPR legit_hard |
|---|---|---|---|---|
| R0 majority class | 20% | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R0 majority class | 50% | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R0 majority class | 100% | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R1 keyword rule (train log-odds lexicon) | 20% | 0.151 [0.102, 0.203] | 0.082 [0.054, 0.114] | 0.004 [0.000, 0.013] |
| R1 keyword rule (train log-odds lexicon) | 50% | 0.581 [0.524, 0.635] | 0.423 [0.367, 0.481] | 0.021 [0.004, 0.041] |
| R1 keyword rule (train log-odds lexicon) | 100% | 0.856 [0.824, 0.885] | 0.833 [0.790, 0.872] | 0.092 [0.055, 0.130] |
| R2 TF-IDF word 1-2gram + logistic regression | 20% | 0.135 [0.086, 0.185] | 0.073 [0.045, 0.102] | 0.000 [0.000, 0.000] |
| R2 TF-IDF word 1-2gram + logistic regression | 50% | 0.769 [0.730, 0.809] | 0.634 [0.583, 0.689] | 0.013 [0.000, 0.029] |
| R2 TF-IDF word 1-2gram + logistic regression | 100% | 0.986 [0.975, 0.995] | 0.978 [0.961, 0.993] | 0.021 [0.004, 0.040] |
| R3 TF-IDF char 3-5gram + linear SVM | 20% | 0.231 [0.174, 0.283] | 0.142 [0.106, 0.178] | 0.025 [0.008, 0.047] |
| R3 TF-IDF char 3-5gram + linear SVM | 50% | 0.783 [0.742, 0.820] | 0.678 [0.624, 0.731] | 0.054 [0.028, 0.084] |
| R3 TF-IDF char 3-5gram + linear SVM | 100% | 0.983 [0.971, 0.992] | 0.987 [0.972, 0.997] | 0.067 [0.040, 0.102] |
| R4 frozen multilingual embeddings + logistic regression | 20% | 0.403 [0.341, 0.460] | 0.306 [0.253, 0.356] | 0.083 [0.052, 0.118] |
| R4 frozen multilingual embeddings + logistic regression | 50% | 0.764 [0.724, 0.801] | 0.744 [0.697, 0.791] | 0.179 [0.127, 0.227] |
| R4 frozen multilingual embeddings + logistic regression | 100% | 0.970 [0.956, 0.982] | 0.991 [0.978, 1.000] | 0.229 [0.175, 0.283] |

### Fraction of turns at which the cumulative alarm first fires (fraud test dialogues)

| recipe | median | p25 | p75 | never alarmed |
|---|---|---|---|---|
| R0 majority class | n/a | n/a | n/a | 100.0% |
| R1 keyword rule (train log-odds lexicon) | 0.500 | 0.400 | 0.700 | 16.7% |
| R2 TF-IDF word 1-2gram + logistic regression | 0.500 | 0.300 | 0.600 | 2.2% |
| R3 TF-IDF char 3-5gram + linear SVM | 0.400 | 0.300 | 0.600 | 1.3% |
| R4 frozen multilingual embeddings + logistic regression | 0.400 | 0.200 | 0.500 | 0.9% |

## ASR-noise robustness (word errors injected into the TEST split only; frozen models and thresholds)

Error mix substitution/deletion/insertion = 60% / 25% / 15%; substitutions and insertions draw from the train vocabulary; seed 13. Injected WER is the exact share of injected edits; measured WER is Levenshtein WER on a sample of test dialogues.

Injected / measured WER: 0%: 0.000 / 0.000; 10%: 0.100 / 0.100; 20%: 0.200 / 0.199; 30%: 0.300 / 0.298; 40%: 0.400 / 0.396; 50%: 0.500 / 0.488

### F1 (fraud)

| recipe | WER 0% | WER 10% | WER 20% | WER 30% | WER 40% | WER 50% |
|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R1 keyword rule (train log-odds lexicon) | 0.856 [0.824, 0.885] | 0.788 [0.754, 0.819] | 0.761 [0.722, 0.795] | 0.709 [0.671, 0.745] | 0.691 [0.655, 0.725] | 0.677 [0.640, 0.715] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.986 [0.975, 0.995] | 0.986 [0.975, 0.995] | 0.982 [0.971, 0.992] | 0.968 [0.951, 0.981] | 0.946 [0.926, 0.963] | 0.922 [0.898, 0.941] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.983 [0.971, 0.992] | 0.976 [0.962, 0.987] | 0.970 [0.956, 0.983] | 0.958 [0.941, 0.975] | 0.956 [0.939, 0.972] | 0.921 [0.896, 0.943] |
| R4 frozen multilingual embeddings + logistic regression | 0.970 [0.956, 0.982] | 0.945 [0.925, 0.962] | 0.932 [0.910, 0.951] | 0.908 [0.884, 0.929] | 0.896 [0.870, 0.920] | 0.846 [0.815, 0.874] |

### FPR on legit

| recipe | WER 0% | WER 10% | WER 20% | WER 30% | WER 40% | WER 50% |
|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R1 keyword rule (train log-odds lexicon) | 0.059 [0.032, 0.093] | 0.134 [0.096, 0.183] | 0.167 [0.124, 0.218] | 0.247 [0.194, 0.302] | 0.285 [0.225, 0.345] | 0.305 [0.249, 0.367] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.004 [0.000, 0.014] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.004 [0.000, 0.014] | 0.004 [0.000, 0.014] | 0.013 [0.000, 0.029] | 0.008 [0.000, 0.022] | 0.004 [0.000, 0.014] | 0.025 [0.007, 0.049] |
| R4 frozen multilingual embeddings + logistic regression | 0.021 [0.004, 0.043] | 0.021 [0.004, 0.043] | 0.033 [0.013, 0.057] | 0.050 [0.026, 0.080] | 0.050 [0.025, 0.080] | 0.067 [0.039, 0.102] |

### FPR on legit_hard

| recipe | WER 0% | WER 10% | WER 20% | WER 30% | WER 40% | WER 50% |
|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R1 keyword rule (train log-odds lexicon) | 0.092 [0.055, 0.130] | 0.179 [0.129, 0.228] | 0.250 [0.195, 0.304] | 0.254 [0.199, 0.308] | 0.371 [0.315, 0.431] | 0.338 [0.277, 0.393] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.008 [0.000, 0.021] | 0.008 [0.000, 0.021] | 0.008 [0.000, 0.022] | 0.004 [0.000, 0.014] | 0.013 [0.000, 0.029] | 0.004 [0.000, 0.014] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.021 [0.004, 0.041] | 0.033 [0.014, 0.059] | 0.037 [0.017, 0.065] | 0.029 [0.011, 0.053] | 0.021 [0.004, 0.041] | 0.046 [0.021, 0.077] |
| R4 frozen multilingual embeddings + logistic regression | 0.017 [0.004, 0.036] | 0.054 [0.030, 0.086] | 0.050 [0.025, 0.081] | 0.087 [0.055, 0.127] | 0.117 [0.078, 0.160] | 0.108 [0.070, 0.147] |

### Recall (fraud)

| recipe | WER 0% | WER 10% | WER 20% | WER 30% | WER 40% | WER 50% |
|---|---|---|---|---|---|---|
| R0 majority class | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| R1 keyword rule (train log-odds lexicon) | 0.833 [0.790, 0.872] | 0.804 [0.760, 0.844] | 0.808 [0.762, 0.847] | 0.757 [0.709, 0.803] | 0.789 [0.744, 0.833] | 0.760 [0.716, 0.807] |
| R2 TF-IDF word 1-2gram + logistic regression | 0.978 [0.961, 0.993] | 0.978 [0.961, 0.993] | 0.972 [0.952, 0.988] | 0.943 [0.915, 0.967] | 0.905 [0.873, 0.937] | 0.858 [0.817, 0.893] |
| R3 TF-IDF char 3-5gram + linear SVM | 0.984 [0.969, 0.997] | 0.981 [0.965, 0.994] | 0.978 [0.961, 0.994] | 0.946 [0.920, 0.970] | 0.934 [0.905, 0.960] | 0.899 [0.863, 0.932] |
| R4 frozen multilingual embeddings + logistic regression | 0.968 [0.949, 0.986] | 0.946 [0.921, 0.968] | 0.927 [0.897, 0.956] | 0.918 [0.885, 0.947] | 0.915 [0.882, 0.944] | 0.830 [0.789, 0.869] |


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
