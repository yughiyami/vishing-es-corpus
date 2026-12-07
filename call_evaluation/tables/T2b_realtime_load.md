# T2b Real-time behaviour: queue, drops and battery temperature

| System (phone, model) | Finals decoded (jobs) | Final windows with no decode (cut reason) | Dropped finals (overflow) | Backlog-mode final decodes | Queue depth at final window: max / mean of session means | Queue wait p90 ms | Battery temp C start -> end (max over sessions) | Battery % start -> end | Max thermal_status |
|---|---|---|---|---|---|---|---|---|---|
| Phone 1, Whisper base, beam 5, full context | 191 | 78 (leading_silence 42, eos 22, silence 13, max_segment 1) | 0 | 1 | 7 / 1.41 | 1531 | 40 -> 41 (max 43) | 11 -> 12 | 0 |
| Phone 1, Whisper base, beam 1, ctx 768 | 191 | 78 (leading_silence 42, eos 22, silence 13, max_segment 1) | 0 | 0 | 6 / 0.94 | 173 | 39 -> 39 (max 39) | 59 -> 56 | 0 |
| Phone 2 (A71), Whisper base, beam 1, ctx 768 | 191 | 78 (leading_silence 42, eos 22, silence 13, max_segment 1) | 0 | 0 | 6 / 0.98 | 306 | 28.8 -> 31.8 (max 31.8) | 100 -> 100 | 0 |
| Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768 | 183 | 86 (leading_silence 42, eos 22, silence 19, max_segment 2, short_pause 1) | 8 | 130 | 11 / 3.57 | 60048 | 31.8 -> 36.3 (max 36.3) | 100 -> 96 | 2 |

- n = 27 sessions per row. Queue depth = number of finals waiting when a final window closed (session JSON `queue_depth_at_final_window`). Start = battery_start of session 1, end = battery_end of session 27; max over the end-of-session readings.
- 'Final windows with no decode' are segments for which the session JSON holds no decode result (listed by the cut reason that closed them: leading_silence, eos, silence, ...); they are in neither the accepted nor the rejected counts.
- Temperature is the battery sensor in whole or tenth degrees as logged, not a controlled variable; phones started the runs at different temperatures and charge levels.
