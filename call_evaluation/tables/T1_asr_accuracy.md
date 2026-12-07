# T1 ASR accuracy on the 27 recorded calls

| System | Device | Ref. words | WER % [95 % CI] | WER % fraud (19) / legit (8) | Key phrases hit (of 141) = % [95 % CI] | Fraud key phrases hit (of 101) = % [95 % CI] | Note |
|---|---|---|---|---|---|---|---|
| Phone 1, Whisper base, beam 5, full context | Phone 1 (POCO X5 Pro) | 1033 | 45.1 [38.9, 50.9] | 48.2 / 35.7 | 70/141 = 49.6 [40.4, 59.4] | 43/101 = 42.6 [32.5, 53.1] |  |
| Phone 1, Whisper base, beam 1, ctx 768 | Phone 1 (POCO X5 Pro) | 1033 | 50.5 [44.3, 56.5] | 52.8 / 43.5 | 60/141 = 42.6 [32.8, 52.5] | 36/101 = 35.6 [25.8, 45.2] |  |
| Phone 2 (A71), Whisper base, beam 1, ctx 768 | Phone 2 (Samsung Galaxy A71) | 1033 | 50.5 [44.3, 56.5] | 52.8 / 43.5 | 60/141 = 42.6 [32.8, 52.5] | 36/101 = 35.6 [25.8, 45.2] |  |
| Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768 | Phone 2 (Samsung Galaxy A71) | 1033 | 36.7 [30.8, 42.7] | 38.2 / 32.2 | 82/141 = 58.2 [49.6, 67.1] | 50/101 = 49.5 [41.1, 58.7] | too slow for real time (see T2) |
| PC faster-whisper base (int8, whole session, global norm) | PC CPU int8 | 1033 | 39.1 [33.6, 45.1] | 40.1 / 36.1 | 87/141 = 61.7 [53.7, 69.5] | 58/101 = 57.4 [48.1, 66.7] |  |
| PC faster-whisper base (per-30 s-window norm, sanity check) | PC CPU int8 | 1033 | 42.8 [35.4, 51.1] | 45.0 / 36.1 | 87/141 = 61.7 [53.7, 69.5] | 58/101 = 57.4 [48.1, 66.7] |  |
| PC faster-whisper small (int8) | PC CPU int8 | 1033 | 28.0 [23.0, 33.2] | 29.3 / 23.9 | 96/141 = 68.1 [60.9, 75.4] | 63/101 = 62.4 [54.2, 70.7] |  |
| PC faster-whisper medium (int8) | PC CPU int8 | 1033 | 27.7 [22.2, 33.8] | 29.2 / 23.1 | 114/141 = 80.9 [73.9, 87.4] | 77/101 = 76.2 [68.1, 84.0] |  |
| F1 Conformer-CTC 6.5 M, greedy (float PyTorch, seg/analytic) | PC CPU float | 1033 | 53.0 [48.6, 57.5] | 53.3 / 52.2 | 64/141 = 45.4 [36.9, 54.2] | 42/101 = 41.6 [32.3, 51.4] |  |
| F1 + lexicon decoder (bgp_v4_b8), int8 engine, analytic | int8 C engine on PC (run_lex_wsl.py) | 1033 | 46.7 [42.6, 50.7] | 46.3 / 47.8 | 66/141 = 46.8 [36.4, 57.1] | 44/101 = 43.6 [30.8, 56.4] |  |
| F1 int8 engine, greedy, analytic | int8 C engine on PC (run_lex_wsl.py) | 1033 | 52.7 [48.3, 56.9] | 52.8 / 52.2 | 66/141 = 46.8 [38.0, 55.8] | 45/101 = 44.6 [34.4, 55.2] |  |
| F1 + lexicon decoder (bgp_v4_b8), int8 engine, calibrated (secondary) | int8 C engine on PC (run_lex_wsl.py) | 1033 | 47.2 [42.8, 51.8] | 46.8 / 48.6 | 68/141 = 48.2 [38.6, 57.8] | 46/101 = 45.5 [33.7, 57.6] |  |
| F1 int8 engine, greedy, calibrated (secondary) | int8 C engine on PC (run_lex_wsl.py) | 1033 | 52.0 [47.7, 56.2] | 52.3 / 51.0 | 63/141 = 44.7 [36.4, 53.0] | 42/101 = 41.6 [32.4, 51.1] |  |

- n = 27 sessions (19 fraud-script, 8 legit), 920.4 s of audio, 1,033 reference words, 141 key phrases (101 in fraud scripts). Scripted calls; reference = the call scripts, not human transcripts.
- WER = (substitutions + deletions + insertions) / reference words, pooled over sessions, after evaluate.py `fold` normalisation (lower case, accents and punctuation removed). Key phrase = fuzzy in-order match of the phrase in the hypothesis (evaluate.py `phrase_hit`).
- 95 % CI = percentile interval of 10000 bootstrap resamples of whole sessions (with replacement, seed 20261127), ratio of pooled sums recomputed per resample (Bisani & Ney, ICASSP 2004). Key-phrase CIs use the same session resampling (phrases within a call are not independent). WER fraud/legit are point estimates (n = 19 / 8 sessions).
- Single run per system. Phone rows use the accepted (post hallucination-filter) text. Phone 1 and A71 `base ctx768` transcripts are identical in 27/27 sessions, so their accuracy is identical by construction; they differ only in timing (T2).
- PC base (per-30 s-window norm) is a sanity-check variant; PC systems decode the whole session with faster-whisper beam 5 and no filter (not the phone's <= 8 s phrase windows). F1 rows: see README for what each F1 configuration is.
- F1 + lexicon decoder rows read `f1-on-calls-20261127/transcripts/lex_calls_*.json` when present; otherwise they are marked pending.
