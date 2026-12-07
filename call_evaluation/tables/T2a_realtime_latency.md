# T2a Real-time behaviour: RTF and final-text lag (phone replay of the 27 calls)

| System (phone, model) | Phone | RTF pooled | RTF per session: median (min-max) | n finals | lag p50 s | p90 s | p95 s | max s | Share <= 3 s: k/n = % [Wilson 95 % CI] | Same share, session-bootstrap 95 % CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Phone 1, Whisper base, beam 5, full context | Phone 1 (POCO X5 Pro) | 0.781 | 0.77 (0.48-1.10) | 134 | 3.49 | 5.36 | 9.20 | 15.11 | 23/134 = 17.2 [11.7, 24.4] | 17.2 [10.0, 25.8] |
| Phone 1, Whisper base, beam 1, ctx 768 | Phone 1 (POCO X5 Pro) | 0.352 | 0.35 (0.24-0.60) | 135 | 1.20 | 1.55 | 4.63 | 8.47 | 127/135 = 94.1 [88.7, 97.0] | 94.1 [83.0, 100.0] |
| Phone 2 (A71), Whisper base, beam 1, ctx 768 | Phone 2 (Samsung Galaxy A71) | 0.532 | 0.53 (0.39-0.63) | 135 | 1.86 | 2.19 | 2.33 | 4.13 | 133/135 = 98.5 [94.8, 99.6] | 98.5 [96.3, 100.0] |
| Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768 | Phone 2 (Samsung Galaxy A71) | 3.619 | 3.73 (1.49-5.39) | 124 | 34.14 | 81.30 | 91.15 | 110.19 | 0/124 = 0.0 [0.0, 3.0] | 0.0 [0.0, 0.0] |

- n = number of accepted finals with text (the text the user would see) pooled over 27 sessions; one value per final. Lag = emission time of the text minus the audio time at which its segment ends (evaluate.py `lag_s`). Percentiles use nearest rank (evaluate.py `pct`).
- RTF = decode wall time / audio duration, pooled over the 27 sessions (920.4 s); RTF > 1 means the decoder falls behind real time. Replay runs at the original packet rate (phone, not live over Bluetooth).
- Wilson CI treats finals as independent, which is optimistic because finals within a call share load and thermal state; the last column resamples whole sessions instead. The 3 s threshold is a target supplied with the analysis request, not a value stored in the files.
- Single run per variant; thermal state not controlled (see T2b); the two A71 runs were executed back to back (small started at the temperature where base ended).
