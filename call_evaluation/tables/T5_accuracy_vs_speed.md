# T5 Accuracy vs speed trade-off (27 calls)

| System | WER % [95 % CI] | Key phrases (of 141) | Final-text lag p50 s | Share of finals <= 3 s % | RTF (what was timed) | p50 <= 3 s? | Non-dominated among phone variants (WER vs lag p50)? |
|---|---|---|---|---|---|---|---|
| Phone 1, Whisper base, beam 5, full context | 45.1 [38.9, 50.9] | 70/141 | 3.49 | 17.2 | 0.781 (phone, replay) | no | yes |
| Phone 1, Whisper base, beam 1, ctx 768 | 50.5 [44.3, 56.5] | 60/141 | 1.20 | 94.1 | 0.352 (phone, replay) | yes | yes |
| Phone 2 (A71), Whisper base, beam 1, ctx 768 | 50.5 [44.3, 56.5] | 60/141 | 1.86 | 98.5 | 0.532 (phone, replay) | yes | no |
| Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768 | 36.7 [30.8, 42.7] | 82/141 | 34.14 | 0.0 | 3.619 (phone, replay) | no | yes |
| PC faster-whisper base (int8, whole session, global norm) | 39.1 [33.6, 45.1] | 87/141 | n/d | n/d | 0.113 (PC CPU, whole-session offline decode) | n/d | n/d |
| PC faster-whisper base (per-30 s-window norm, sanity check) | 42.8 [35.4, 51.1] | 87/141 | n/d | n/d | 0.074 (PC CPU, whole-session offline decode) | n/d | n/d |
| PC faster-whisper small (int8) | 28.0 [23.0, 33.2] | 96/141 | n/d | n/d | 0.248 (PC CPU, whole-session offline decode) | n/d | n/d |
| PC faster-whisper medium (int8) | 27.7 [22.2, 33.8] | 114/141 | n/d | n/d | 2.337 (PC CPU, whole-session offline decode) | n/d | n/d |
| F1 Conformer-CTC 6.5 M, greedy (float PyTorch, seg/analytic) | 53.0 [48.6, 57.5] | 64/141 | n/d | n/d | 0.007 (PC CPU float, front end + model) | n/d | n/d |
| F1 + lexicon decoder (bgp_v4_b8), int8 engine, analytic | 46.7 [42.6, 50.7] | 66/141 | n/d | n/d | 0.103 (C engine, per results_lexicon.json) | n/d | n/d |
| F1 int8 engine, greedy, analytic | 52.7 [48.3, 56.9] | 66/141 | n/d | n/d | n/d | n/d | n/d |
| F1 + lexicon decoder (bgp_v4_b8), int8 engine, calibrated (secondary) | 47.2 [42.8, 51.8] | 68/141 | n/d | n/d | n/d | n/d | n/d |
| F1 int8 engine, greedy, calibrated (secondary) | 52.0 [47.7, 56.2] | 63/141 | n/d | n/d | n/d | n/d | n/d |

- n = 27 sessions. Lag exists only for the on-phone streaming replays; PC and F1 runs decode offline from stored features and have no per-final lag (n/d). Their RTF is the PC wall time over 920.4 s of audio and is not comparable with phone RTF (different hardware, no streaming).
- Non-dominated = no other phone variant has both lower-or-equal WER and lower-or-equal lag p50 (with one strictly lower). Four points only; one run each.
- F1 + lexicon RTF is `rtf_engine_lexicon` of results_lexicon.json (encoder incl. front end + lexicon decode CPU seconds / 920.4 s, PC); not re-timed here. No on-board (ESP32-S3) RTF for F1 is computed here: the only such number in the F1 README is quoted from other measurements on other audio (52 clips), so it is not reproduced in this table (n/d).
