# T3 Effect of the hallucination filter (accepted text vs all decoded finals)

| System (phone, model) | Finals decoded | Rejected by filter (reason) | Rejected with raw decode | Words in those raw decodes | WER % accepted only (deployed) [95 % CI] | WER % all decoded finals [95 % CI] | dWER pp (all - accepted) [paired 95 % CI] | Key phrases accepted / all (of 141) | Fraud key phrases accepted / all (of 101) |
|---|---|---|---|---|---|---|---|---|---|
| Phone 1, Whisper base, beam 5, full context | 191 | 57 (low_confidence 48, tail_loop 4, low_density 2, char_repetition 2, no_content 1) | 57 | 190 | 45.1 [38.9, 50.9] | 61.1 [52.0, 69.2] | +16.0 [+9.9, +22.4] | 70 / 71 | 43 / 44 |
| Phone 1, Whisper base, beam 1, ctx 768 | 191 | 56 (low_confidence 48, low_density 4, compression_ratio 2, no_content 2) | 56 | 110 | 50.5 [44.3, 56.5] | 57.9 [49.7, 65.9] | +7.4 [+3.8, +12.1] | 60 / 62 | 36 / 38 |
| Phone 2 (A71), Whisper base, beam 1, ctx 768 | 191 | 56 (low_confidence 48, low_density 4, compression_ratio 2, no_content 2) | 56 | 110 | 50.5 [44.3, 56.5] | 57.9 [49.7, 65.9] | +7.4 [+3.8, +12.1] | 60 / 62 | 36 / 38 |
| Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768 | 183 | 59 (low_confidence 56, no_content 2, low_density 1) | 59 | 66 | 36.7 [30.8, 42.7] | 40.2 [33.9, 46.4] | +3.5 [+2.3, +4.6] | 82 / 82 | 50 / 50 |

- n = 27 sessions. 'All decoded finals' = accepted text plus the first raw decode of every filter-rejected final (the rule of asr-ceiling run_ceiling.py `lines_all_finals`); windows without any decode are in neither column.
- Positive dWER means the filter lowers WER against the script. This only measures net agreement with the script (rejected text is mostly insertions); it does not show that every rejected segment was a hallucination, nor what the filter does to detection.
- Filter reasons are counted from session JSON `filter.by_reason`; 'Rejected' counts finals with a rejected_reason. The A71 small q5_1 run decoded 183 finals (8 dropped by overflow), so its counts are not comparable to the base runs (191).
- Paired CI: session bootstrap, same resamples for both texts, seed as in T1.
