# Paper-grade tables, statistics and figures (vishing detector, 27 recorded calls)

Everything here is computed from measurement files that already existed; nothing was re-measured, no phone or network
was used, and no source folder was modified. Regenerate with one command (about 1 minute):

```
cd call_evaluation   # in the original project: docs/tesis/paper-results-20261127
PYTHONIOENCODING=utf-8 python make_tables.py
```

Use the system Python (3.13, numpy 2.4, matplotlib 3.11, scipy 1.18). Do not add `-I`: numpy lives in the user site-packages,
which isolated mode ignores. Without matplotlib the script still writes `figure_data/*.csv`; without scipy only the Wilcoxon
column becomes n/d. The two venvs (`.venv-asr-ceiling`, `s3-context-limit-benchmark/.venv`) have numpy but no matplotlib, so the
system Python is the one to use. The script imports the thesis scorer `../replay-asr-20261112/tools/evaluate.py` (not copied) and
never writes bytecode into the source folders.

## Sources read

| Folder | Files used |
|---|---|
| `../replay-asr-20261112/<variant>/` | `session_NN.json` (transcript, finals, lag, queue, filter, battery), `offline.jsonl` (lexical/semantic lights), `metrics.json` (only for cross-checks); variants `final-t4`, `final-ctx768`, `a71-base-ctx768`, `a71-smallq5-ctx768` |
| `../asr-ceiling-20261126/` | `transcripts/{base-global,base-window,small-global,medium-global}-beam5.json`, `results.json`, `results_phone_filter.json` |
| `../f1-on-calls-20261127/` (read only) | `transcripts/calls_*.json`, `results_calls.json`, and, now present, `transcripts/lex_calls_*.json`, `results_lexicon.json` |

The F1 lexicon rows are read from `lex_calls_*.json` if they exist, otherwise they are printed as "pending". They were present
when this was run; if that folder changes, rerun the script. The lexicon files were produced by another agent's run; their
internals were not audited here beyond reproducing their WER/key-phrase counts (R0).

## Outputs

| File (in `tables/`, each as `.md` + `.csv`) | Content |
|---|---|
| `T1_asr_accuracy` | WER with 95 % session-bootstrap CI, fraud/legit WER, key phrases and fraud key phrases (with CIs) for 13 systems |
| `T1b_asr_paired_comparisons` | 17 paired comparisons: paired-bootstrap dWER CI, P(A better), bootstrap p (+ Holm), exact sign test, Wilcoxon, key-phrase delta |
| `T1c_f1_greedy_variants` | all 12 F1 greedy configurations with CIs (supplementary, no selection) |
| `T2a_realtime_latency` | RTF, lag p50/p90/p95/max with n, share of finals <= 3 s (Wilson and session-bootstrap CI) per phone variant |
| `T2b_realtime_load` | decoded finals, windows without decode, dropped finals, backlog decodes, queue depth, queue wait, battery temperature/charge |
| `T3_hallucination_filter` | accepted vs all decoded finals: WER, paired CI of the difference, key phrases, rejection reasons |
| `T4_detection` / `T4b_...` | TP/FP/FN/TN, sensitivity, specificity, precision, F1, false-alarm rate with CIs, per layer; T4 = 19 positives, T4b = 18 (evaluate.py convention) |
| `T4c_missed_and_false_alarm_sessions` | which sessions were missed or raised false alarms, per layer |
| `T5_accuracy_vs_speed` | WER vs lag p50 / RTF across systems, Pareto flag among the phone variants |
| `R0_reproduction_checks` | 68 recomputed numbers vs the values stored in the source folders (0 mismatches at the time of writing) |

| File (in `figures/`, PNG 300 dpi + SVG, Spanish labels, Okabe-Ito palette) | Content |
|---|---|
| `F1_wer_con_ic` | WER with 95 % CI bars per system (the secondary int8-engine greedy and "calibrated" F1 rows are only in the tables) |
| `F2_retraso_ecdf` | ECDF of final-text lag per phone variant, 3 s target line, log x axis |
| `F3_precision_vs_velocidad` | (a) WER vs lag p50 (phone); (b) WER vs RTF (all systems, PC/F1 offline) |
| `F4_deteccion_por_capa` | sensitivity and false-alarm rate per layer with Wilson CIs, for the two phone transcripts with offline detection files |

`figure_data/` holds the numbers behind every figure as CSV.

## Definitions

- **Session set**: 27 calls, 920.4 s, 1,033 reference words, 141 key phrases (101 in the 19 fraud-script calls). Fraud-script = expected light is not VERDE (ROJO 9, "ROJO?" 9, AMARILLO 1); legit = VERDE (8).
- **WER**: (substitutions + deletions + insertions) / reference words, pooled over sessions, after `fold` (lower case, accents/punctuation removed). Reference = the call scripts (`campana-offline-20261105/scripts.json`).
- **Key phrase hit**: fuzzy in-order match of the phrase in the hypothesis (`evaluate.py phrase_hit`); rate = hits / 141 (fraud: / 101).
- **Bootstrap CI** (Bisani and Ney, "Bootstrap estimates for confidence intervals in ASR performance evaluation", ICASSP 2004): 10,000 resamples of whole sessions with replacement, fixed seed 20261127; the ratio of pooled sums is recomputed per resample; 95 % interval = 2.5th/97.5th percentiles. Paired comparisons reuse identical resamples for both systems; dWER = WER(A) - WER(B).
- **P(A better)**: share of resamples with WER(A) < WER(B). **p boot** = 2 min(share dWER <= 0, share dWER >= 0), floor 1/10,000; **Holm** adjusts over the 17 comparisons. "Significant" in T1b means the 95 % CI of dWER excludes 0 (no multiplicity correction); Holm p is shown beside it. **Sign test**: exact two-sided binomial on sessions where one system has the lower per-session WER. **Wilcoxon**: signed-rank on per-session WER differences.
- **RTF**: sum of decode wall time / sum of audio time (phone: session `decode_wall_s`; PC: transcription time from `results.json`; F1: `rtf_frontend_plus_model`; F1 lexicon: `rtf_engine_lexicon`). RTF > 1 = cannot keep up with real time. PC/F1 RTFs are not comparable with phone RTFs.
- **Final-text lag**: `lag_s` per final = emission time minus audio time at the end of the segment, over accepted finals that have text (what the user sees); nearest-rank percentiles. **Share <= 3 s** with Wilson 95 % interval (treats finals as independent, optimistic) and, beside it, a session-resampling bootstrap interval. The 3 s threshold was given with the request; it is not stored in the data.
- **Queue depth**: finals waiting when a final window closed (`queue_depth_at_final_window`). **Dropped finals** = `finals_dropped_overflow`. **Temperature**: battery sensor, session 1 start to session 27 end, plus the maximum end-of-session reading.
- **Filter effect (T3)**: "all decoded finals" = accepted text plus the first raw decode of each filter-rejected final.
- **Detection (T4)**: one decision per call from `offline.jsonl` `final.lexical` / `final.semantic`. Alert rules: red (= ROJO) and yellow-or-red (AMARILLO or ROJO). "Either layer" is the maximum of both, derived here (not an app output). TP/FN over the 19 fraud-script calls, FP/TN over the 8 legit calls. Sensitivity, specificity, precision, false-alarm rate (= 1 - specificity): Wilson 95 %. F1: stratified session bootstrap (fraud and legit resampled separately).

## Main findings (all from the tables)

- Phone, same phone and settings: Whisper small q5_1 36.7 % vs base 50.5 % WER (dWER -13.8 pp, CI [-19.1, -9.0], significant, Holm p 0.002), but small runs at RTF 3.62 with lag p50 34 s and 0 of 124 finals within 3 s: not usable in real time.
- Phone base beam 5 + full context (45.1 %) beats beam 1 + ctx 768 (50.5 %) by 5.4 pp (CI [-8.8, -2.4], significant) at the cost of lag p50 3.49 s vs 1.20 s (17 % vs 94 % of finals within 3 s on phone 1). Phone 1 and A71 `base ctx768` produced identical transcripts in 27/27 calls; they differ only in timing (A71 lag p50 1.86 s, 98.5 % within 3 s).
- F1 greedy (53.0 %) is significantly worse than phone base beam 5 (+7.9 pp, CI [+3.6, +12.5]); against phone base beam 1/ctx 768 the difference is not significant (+2.5 pp, CI [-1.8, +6.7]). F1 + lexicon (int8 engine, 46.7 %) improves on its own greedy decoding (-6.0 pp, CI [-7.9, -4.2], same engine) and is not significantly different from phone base beam 5 (+1.5 pp, CI [-3.4, +6.4]) or beam 1 (-3.9 pp, CI [-8.5, +0.7]); it is significantly worse than phone small and PC small.
- PC small vs PC base: significant (-11.1 pp); PC medium vs small: not significant on WER (-0.3 pp) although key phrases differ. PC base vs phone base beam 5 (-6.0 pp) and PC small vs phone small (-8.7 pp) are nominally significant but not robust after Holm correction (p 0.14 and 0.047) and mix decoder, segmentation and quantisation effects.
- Hallucination filter: lowers WER against the script in all four phone runs (e.g. 61.1 % to 45.1 % for beam 5), at a cost of 1 to 2 key phrases at most; this is agreement with the script only.
- Detection (scripted, n = 19 + 8): semantic yellow-or-red reaches 18/19 (final-t4) and 19/19 (final-ctx768) but with 4/8 and 5/8 false alarms; semantic red gives 16/19 with 2/8 and 15/19 with 3/8; the lexical layer alone has no false alarms but sensitivity of 3-6/19. All intervals are wide (upper bound of the false-alarm CI reaches 79 % and 86 % for 4/8 and 5/8).

## Limits

- **Single run per variant**, one pass each; run-to-run noise (documented in the replay README, e.g. RTF 1.07 vs 0.86 for the same configuration) is not captured by the session bootstrap, which only reflects call-to-call variability.
- **Replay, not live**: packets are re-delivered from stored MEL1 files at the original rate; the Bluetooth link, call audio path and user interaction are not exercised. PC and F1 runs decode stored features offline and have no per-final lag.
- **Reference = scripts, not human transcripts**: any deviation of the speakers from the script counts as an error for every system equally; absolute WER is therefore inflated and only relative comparisons are meaningful. Key phrases use fuzzy matching.
- **Narrowband calls**: all 27 sessions were captured over CVSD 8 kHz (bins above 4 kHz are at the noise floor), which affects every system.
- **Small n**: 27 sessions (19 + 8), 1,033 words, 141 key phrases; detection rests on 19 positives and 8 negatives with one scripted scenario per code. Confidence intervals, especially for the false-alarm rate, are very wide. Several tests are run without a full multiplicity correction (Holm is provided for the bootstrap p-values).
- **Scripted calls**: not spontaneous fraud or real legitimate calls.
- **Thermal state and charge not controlled**: phones started at different temperatures and battery levels (phone 1 `final-t4` at 11 % and 40 C, plugged in; A71 runs at 100 % and about 29-32 C, small run started where base ended); latency may reflect thermal throttling and runs are not randomised.
- **Calls partly used for tuning**: some of these calls were used while tuning the system (per the analysis brief), so detection figures are not an independent test.
- **Identity of models/phones** comes from variant names and the task brief (`config.json` has no model-file or device-name field): `final-*` = phone 1 (POCO X5 Pro, per the replay README), `a71-*` = Samsung Galaxy A71, `a71-smallq5-ctx768` = Whisper small q5_1.
- **a71 detection**: no `offline.jsonl` / `semantic_scores.json` exist for the A71 variants, so detection is n/d for them (the A71 base transcripts equal the phone 1 `final-ctx768` ones, but the classifier was not run on them here).
- **Mixed systems in comparisons**: PC vs phone, F1 float vs int8 engine, and the lexicon-decoder files (another agent's output) differ in more than one factor; the F1 lexicon device is listed as "int8 C engine on PC" because that is what the scoring script's docstring states.
- No ESP32-S3 board RTF is tabulated: the only such figure in the sources is quoted from other audio, not computed from these files (n/d).
