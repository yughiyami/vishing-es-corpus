# T4 Detection on the 27 scripted calls, per layer (positives = 19 fraud-script sessions, negatives = 8 legitimate)

| ASR transcript (phone variant) | Layer / alert rule | TP / FP / FN / TN | Sensitivity % [Wilson 95 %] | Specificity % [Wilson 95 %] | Precision % [Wilson 95 %] | F1 % [stratified bootstrap 95 %] | False-alarm rate % [Wilson 95 %] |
|---|---|---|---|---|---|---|---|
| final-t4 | Lexical, red | 3/0/16/8 | 15.8 [5.5, 37.6] | 100.0 [67.6, 100.0] | 100.0 [43.9, 100.0] | 27.3 [0.0, 48.0] | 0.0 [0.0, 32.4] |
| final-t4 | Lexical, yellow or red | 6/0/13/8 | 31.6 [15.4, 54.0] | 100.0 [67.6, 100.0] | 100.0 [61.0, 100.0] | 48.0 [19.0, 69.0] | 0.0 [0.0, 32.4] |
| final-t4 | Semantic, red | 16/2/3/6 | 84.2 [62.4, 94.5] | 75.0 [40.9, 92.9] | 88.9 [67.2, 96.9] | 86.5 [74.3, 97.3] | 25.0 [7.1, 59.1] |
| final-t4 | Semantic, yellow or red | 18/4/1/4 | 94.7 [75.4, 99.1] | 50.0 [21.5, 78.5] | 81.8 [61.5, 92.7] | 87.8 [80.0, 95.0] | 50.0 [21.5, 78.5] |
| final-t4 | Either layer (max), red [derived] | 16/2/3/6 | 84.2 [62.4, 94.5] | 75.0 [40.9, 92.9] | 88.9 [67.2, 96.9] | 86.5 [74.3, 97.3] | 25.0 [7.1, 59.1] |
| final-t4 | Either layer (max), yellow or red [derived] | 18/4/1/4 | 94.7 [75.4, 99.1] | 50.0 [21.5, 78.5] | 81.8 [61.5, 92.7] | 87.8 [80.0, 95.0] | 50.0 [21.5, 78.5] |
| final-ctx768 | Lexical, red | 4/0/15/8 | 21.1 [8.5, 43.3] | 100.0 [67.6, 100.0] | 100.0 [51.0, 100.0] | 34.8 [10.0, 59.3] | 0.0 [0.0, 32.4] |
| final-ctx768 | Lexical, yellow or red | 5/0/14/8 | 26.3 [11.8, 48.8] | 100.0 [67.6, 100.0] | 100.0 [56.6, 100.0] | 41.7 [10.0, 64.3] | 0.0 [0.0, 32.4] |
| final-ctx768 | Semantic, red | 15/3/4/5 | 78.9 [56.7, 91.5] | 62.5 [30.6, 86.3] | 83.3 [60.8, 94.2] | 81.1 [66.7, 92.3] | 37.5 [13.7, 69.4] |
| final-ctx768 | Semantic, yellow or red | 19/5/0/3 | 100.0 [83.2, 100.0] | 37.5 [13.7, 69.4] | 79.2 [59.5, 90.8] | 88.4 [84.4, 95.0] | 62.5 [30.6, 86.3] |
| final-ctx768 | Either layer (max), red [derived] | 16/3/3/5 | 84.2 [62.4, 94.5] | 62.5 [30.6, 86.3] | 84.2 [62.4, 94.5] | 84.2 [72.2, 94.7] | 37.5 [13.7, 69.4] |
| final-ctx768 | Either layer (max), yellow or red [derived] | 19/5/0/3 | 100.0 [83.2, 100.0] | 37.5 [13.7, 69.4] | 79.2 [59.5, 90.8] | 88.4 [84.4, 95.0] | 62.5 [30.6, 86.3] |

- Scripted calls: 19 fraud-script sessions (expected ROJO 9, 'ROJO?' 9, AMARILLO 1) and 8 legitimate-script sessions (expected VERDE) = 27 sessions, one decision per session; a single scripted scenario per code, recorded once.
- Alert rules: 'red' = final light is ROJO; 'yellow or red' = AMARILLO or ROJO. Lexical and semantic lights are the `final` fields of offline.jsonl (no cloud). 'Either layer' is the maximum severity of the two, derived here, not a separate app output.
- Sensitivity = TP/(TP+FN); specificity = TN/(TN+FP); precision = TP/(TP+FP) (n/d when no alerts); false-alarm rate = FP/(FP+TN) = 1 - specificity. Wilson score intervals. F1 = 2TP/(2TP+FP+FN) is not a binomial proportion: its CI is a stratified session bootstrap (10000 resamples, seed 20261127, fraud and legit sessions resampled separately).
- Intervals are wide because n = 19 and 8; with 8 legitimate sessions the false-alarm rate cannot be pinned down tighter than tens of percentage points. Per the analysis brief, some of these calls were also used while tuning the system, so the figures are not an independent test.
- a71-base-ctx768 and a71-smallq5-ctx768 have no offline.jsonl / semantic_scores.json in the replay folder: detection n/d (a71-base-ctx768 has the same transcripts as final-ctx768 in 27/27 sessions but the classifier was not run on it).
