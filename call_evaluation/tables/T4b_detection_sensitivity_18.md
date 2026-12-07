# T4b Same, positives restricted to the 18 sessions expected ROJO or ROJO? (evaluate.py convention; AMARILLO script L excluded)

| ASR transcript (phone variant) | Layer / alert rule | TP / FP / FN / TN | Sensitivity % [Wilson 95 %] | Specificity % [Wilson 95 %] | Precision % [Wilson 95 %] | F1 % [stratified bootstrap 95 %] | False-alarm rate % [Wilson 95 %] |
|---|---|---|---|---|---|---|---|
| final-t4 | Lexical, red | 3/0/15/8 | 16.7 [5.8, 39.2] | 100.0 [67.6, 100.0] | 100.0 [43.9, 100.0] | 28.6 [0.0, 50.0] | 0.0 [0.0, 32.4] |
| final-t4 | Lexical, yellow or red | 6/0/12/8 | 33.3 [16.3, 56.3] | 100.0 [67.6, 100.0] | 100.0 [61.0, 100.0] | 50.0 [20.0, 71.4] | 0.0 [0.0, 32.4] |
| final-t4 | Semantic, red | 15/2/3/6 | 83.3 [60.8, 94.2] | 75.0 [40.9, 92.9] | 88.2 [65.7, 96.7] | 85.7 [72.7, 97.1] | 25.0 [7.1, 59.1] |
| final-t4 | Semantic, yellow or red | 17/4/1/4 | 94.4 [74.2, 99.0] | 50.0 [21.5, 78.5] | 81.0 [60.0, 92.3] | 87.2 [78.0, 94.7] | 50.0 [21.5, 78.5] |
| final-t4 | Either layer (max), red [derived] | 15/2/3/6 | 83.3 [60.8, 94.2] | 75.0 [40.9, 92.9] | 88.2 [65.7, 96.7] | 85.7 [72.7, 97.1] | 25.0 [7.1, 59.1] |
| final-t4 | Either layer (max), yellow or red [derived] | 17/4/1/4 | 94.4 [74.2, 99.0] | 50.0 [21.5, 78.5] | 81.0 [60.0, 92.3] | 87.2 [78.0, 94.7] | 50.0 [21.5, 78.5] |
| final-ctx768 | Lexical, red | 4/0/14/8 | 22.2 [9.0, 45.2] | 100.0 [67.6, 100.0] | 100.0 [51.0, 100.0] | 36.4 [10.5, 61.5] | 0.0 [0.0, 32.4] |
| final-ctx768 | Lexical, yellow or red | 5/0/13/8 | 27.8 [12.5, 50.9] | 100.0 [67.6, 100.0] | 100.0 [56.6, 100.0] | 43.5 [10.5, 66.7] | 0.0 [0.0, 32.4] |
| final-ctx768 | Semantic, red | 14/3/4/5 | 77.8 [54.8, 91.0] | 62.5 [30.6, 86.3] | 82.4 [59.0, 93.8] | 80.0 [64.7, 91.9] | 37.5 [13.7, 69.4] |
| final-ctx768 | Semantic, yellow or red | 18/5/0/3 | 100.0 [82.4, 100.0] | 37.5 [13.7, 69.4] | 78.3 [58.1, 90.3] | 87.8 [83.7, 94.7] | 62.5 [30.6, 86.3] |
| final-ctx768 | Either layer (max), red [derived] | 15/3/3/5 | 83.3 [60.8, 94.2] | 62.5 [30.6, 86.3] | 83.3 [60.8, 94.2] | 83.3 [70.6, 94.4] | 37.5 [13.7, 69.4] |
| final-ctx768 | Either layer (max), yellow or red [derived] | 18/5/0/3 | 100.0 [82.4, 100.0] | 37.5 [13.7, 69.4] | 78.3 [58.1, 90.3] | 87.8 [83.7, 94.7] | 62.5 [30.6, 86.3] |

- n = 18 positives + 8 negatives. This reproduces the `fraud_red` / `fraud_yellow_or_red` / `legit_false_alarm` counts of metrics.json (see R0).
- Alert rules: 'red' = final light is ROJO; 'yellow or red' = AMARILLO or ROJO. Lexical and semantic lights are the `final` fields of offline.jsonl (no cloud). 'Either layer' is the maximum severity of the two, derived here, not a separate app output.
- Sensitivity = TP/(TP+FN); specificity = TN/(TN+FP); precision = TP/(TP+FP) (n/d when no alerts); false-alarm rate = FP/(FP+TN) = 1 - specificity. Wilson score intervals. F1 = 2TP/(2TP+FP+FN) is not a binomial proportion: its CI is a stratified session bootstrap (10000 resamples, seed 20261127, fraud and legit sessions resampled separately).
- Intervals are wide because n = 19 and 8; with 8 legitimate sessions the false-alarm rate cannot be pinned down tighter than tens of percentage points. Per the analysis brief, some of these calls were also used while tuning the system, so the figures are not an independent test.
- a71-base-ctx768 and a71-smallq5-ctx768 have no offline.jsonl / semantic_scores.json in the replay folder: detection n/d (a71-base-ctx768 has the same transcripts as final-ctx768 in 27/27 sessions but the classifier was not run on it).
