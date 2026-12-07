# R0 Reproduction checks (computed here vs numbers stored in the source folders)

| Source | Quantity | Computed here | Stored in source | Match |
|---|---|---|---|---|
| final-t4/metrics.json | wer | 0.451 | 0.451 | yes |
| final-t4/metrics.json | key_phrases | 70/141 | 70/141 | yes |
| final-t4/metrics.json | key_phrases_fraud | 43/101 | 43/101 | yes |
| final-ctx768/metrics.json | wer | 0.505 | 0.505 | yes |
| final-ctx768/metrics.json | key_phrases | 60/141 | 60/141 | yes |
| final-ctx768/metrics.json | key_phrases_fraud | 36/101 | 36/101 | yes |
| a71-base-ctx768/metrics.json | wer | 0.505 | 0.505 | yes |
| a71-base-ctx768/metrics.json | key_phrases | 60/141 | 60/141 | yes |
| a71-base-ctx768/metrics.json | key_phrases_fraud | 36/101 | 36/101 | yes |
| a71-smallq5-ctx768/metrics.json | wer | 0.367 | 0.367 | yes |
| a71-smallq5-ctx768/metrics.json | key_phrases | 82/141 | 82/141 | yes |
| a71-smallq5-ctx768/metrics.json | key_phrases_fraud | 50/101 | 50/101 | yes |
| asr-ceiling/results.json | base-global-beam5 errors | 404 | 404 | yes |
| asr-ceiling/results.json | base-global-beam5 wer | 0.391 | 0.391 | yes |
| asr-ceiling/results.json | base-global-beam5 key_phrases | 87/141 | 87/141 | yes |
| asr-ceiling/results.json | base-global-beam5 key_phrases_fraud | 58/101 | 58/101 | yes |
| asr-ceiling/results.json | base-window-beam5 errors | 442 | 442 | yes |
| asr-ceiling/results.json | base-window-beam5 wer | 0.428 | 0.428 | yes |
| asr-ceiling/results.json | base-window-beam5 key_phrases | 87/141 | 87/141 | yes |
| asr-ceiling/results.json | base-window-beam5 key_phrases_fraud | 58/101 | 58/101 | yes |
| asr-ceiling/results.json | small-global-beam5 errors | 289 | 289 | yes |
| asr-ceiling/results.json | small-global-beam5 wer | 0.28 | 0.28 | yes |
| asr-ceiling/results.json | small-global-beam5 key_phrases | 96/141 | 96/141 | yes |
| asr-ceiling/results.json | small-global-beam5 key_phrases_fraud | 63/101 | 63/101 | yes |
| asr-ceiling/results.json | medium-global-beam5 errors | 286 | 286 | yes |
| asr-ceiling/results.json | medium-global-beam5 wer | 0.277 | 0.277 | yes |
| asr-ceiling/results.json | medium-global-beam5 key_phrases | 114/141 | 114/141 | yes |
| asr-ceiling/results.json | medium-global-beam5 key_phrases_fraud | 77/101 | 77/101 | yes |
| f1/results_calls.json | seg/analytic errors | 548 | 548 | yes |
| f1/results_calls.json | seg/analytic wer | 0.53 | 0.53 | yes |
| f1/results_calls.json | seg/analytic key_phrases | 64/141 | 64/141 | yes |
| f1/results_lexicon.json | seg_analytic_PRIMARY/bgp_v4_b8 errors | 482 | 482 | yes |
| f1/results_lexicon.json | seg_analytic_PRIMARY/bgp_v4_b8 key_phrases | 66/141 | 66/141 | yes |
| f1/results_lexicon.json | seg_analytic_PRIMARY/greedy errors | 544 | 544 | yes |
| f1/results_lexicon.json | seg_analytic_PRIMARY/greedy key_phrases | 66/141 | 66/141 | yes |
| replay-asr-20261112 | sessions whose transcript is identical, phone 1 ctx768 vs A71 base | 27/27 |  | info |
| final-t4/metrics.json | rtf | 0.781 | 0.781 | yes |
| final-t4/metrics.json | final_lag n/p50/p90/max | 134/3.486/5.356/15.107 | 134/3.486/5.356/15.107 | yes |
| final-t4/metrics.json | dropped / queue_depth_max | 0/7 | 0/7 | yes |
| final-t4/metrics.json | temp start/end/max | 40/41/43 | 40/41/43 | yes |
| final-ctx768/metrics.json | rtf | 0.352 | 0.352 | yes |
| final-ctx768/metrics.json | final_lag n/p50/p90/max | 135/1.203/1.554/8.468 | 135/1.203/1.554/8.468 | yes |
| final-ctx768/metrics.json | dropped / queue_depth_max | 0/6 | 0/6 | yes |
| final-ctx768/metrics.json | temp start/end/max | 39/39/39 | 39/39/39 | yes |
| a71-base-ctx768/metrics.json | rtf | 0.532 | 0.532 | yes |
| a71-base-ctx768/metrics.json | final_lag n/p50/p90/max | 135/1.861/2.19/4.126 | 135/1.861/2.19/4.126 | yes |
| a71-base-ctx768/metrics.json | dropped / queue_depth_max | 0/6 | 0/6 | yes |
| a71-base-ctx768/metrics.json | temp start/end/max | 28.8/31.8/31.8 | 28.8/31.8/31.8 | yes |
| a71-smallq5-ctx768/metrics.json | rtf | 3.619 | 3.619 | yes |
| a71-smallq5-ctx768/metrics.json | final_lag n/p50/p90/max | 124/34.143/81.297/110.194 | 124/34.143/81.297/110.194 | yes |
| a71-smallq5-ctx768/metrics.json | dropped / queue_depth_max | 8/11 | 8/11 | yes |
| a71-smallq5-ctx768/metrics.json | temp start/end/max | 31.8/36.3/36.3 | 31.8/36.3/36.3 | yes |
| asr-ceiling/results_phone_filter.json | final-ctx768 wer accepted/all | 0.505/0.579 | 0.505/0.579 | yes |
| asr-ceiling/results_phone_filter.json | final-ctx768 key accepted/all | 60/62 | 60/62 | yes |
| asr-ceiling/results_phone_filter.json | final-t4 wer accepted/all | 0.451/0.611 | 0.451/0.611 | yes |
| asr-ceiling/results_phone_filter.json | final-t4 key accepted/all | 70/71 | 70/71 | yes |
| final-t4/metrics.json | Lexical, red TP/(TP+FN), n=18 | 3/18 | 3/18 | yes |
| final-t4/metrics.json | Lexical, yellow or red TP/(TP+FN), n=18 | 6/18 | 6/18 | yes |
| final-t4/metrics.json | Semantic, red TP/(TP+FN), n=18 | 15/18 | 15/18 | yes |
| final-t4/metrics.json | Semantic, yellow or red TP/(TP+FN), n=18 | 17/18 | 17/18 | yes |
| final-t4/metrics.json | lexical false alarm (legit non-green) | 0/8 | 0/8 | yes |
| final-t4/metrics.json | semantic false alarm (legit non-green) | 4/8 | 4/8 | yes |
| final-ctx768/metrics.json | Lexical, red TP/(TP+FN), n=18 | 4/18 | 4/18 | yes |
| final-ctx768/metrics.json | Lexical, yellow or red TP/(TP+FN), n=18 | 5/18 | 5/18 | yes |
| final-ctx768/metrics.json | Semantic, red TP/(TP+FN), n=18 | 14/18 | 14/18 | yes |
| final-ctx768/metrics.json | Semantic, yellow or red TP/(TP+FN), n=18 | 18/18 | 18/18 | yes |
| final-ctx768/metrics.json | lexical false alarm (legit non-green) | 0/8 | 0/8 | yes |
| final-ctx768/metrics.json | semantic false alarm (legit non-green) | 5/8 | 5/8 | yes |

- 'NO' marks any disagreement; 'info' rows are not comparisons against a stored number.
