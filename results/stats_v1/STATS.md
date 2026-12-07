# Corpus statistics (snapshot)

Computed 2026-11-27T13:55:16Z UTC on 3,977 dialogues; first / last generation timestamp 2026-11-26T20:08:48Z / 2026-11-27T13:38:40Z.
Input: 3,977 complete lines read (sha256 of those bytes `8b2df963717e0032`); partial last line ignored: False; unparsable lines: none.

## Assumptions

- Speaking rate: 150 words per minute, defined in `corpus/checks.py`.
- Hours: hours = sum(word_count) * 60 / speech_rate_wpm / 3600.
- Words: word_count = whitespace-separated words in all turns (corpus/checks.py: count_words).
- Not counted: pauses, overlapping speech, ring and silence time; this is a lower bound on call duration.
- Target: 105 h (`tools/run_checkpoints.py: TARGET_HOURS`).
- Not in the schema (not reported): channel: No channel field: every record is a text transcript of a phone call.; persona: No persona field. The closest fields are scenario.caller_gender, scenario.victim_age_band, scenario.region, scenario.formality and victim_behavior, all reported.

## Totals and progress

| dialogues | turns | words | est. hours | mean seconds | stories | cells | word_count mismatches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,977 | 60,530 | 967,490 | 107.50 | 97.3 | 360 | 1,638 | 0 |

Estimated speech: 107.5 h of the 105 h target (102.4%); target reached.

## Per class

| class | dialogues | share | turns | words | est. speech (h) | mean words | mean turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| fraud | 1,594 | 40.1% | 24,933 | 432,820 | 48.1 | 272 | 15.6 |
| legit | 1,194 | 30.0% | 18,057 | 250,867 | 27.9 | 210 | 15.1 |
| legit_hard | 1,189 | 29.9% | 17,540 | 283,803 | 31.5 | 239 | 14.8 |
| **all** | **3,977** | 100.0% | 60,530 | 967,490 | **107.5** | 243 | 15.2 |

## Per fraud family (domain)

| fraud family (domain) | fraud | legit | legit_hard | est. speech (h) |
|---|---:|---:|---:|---:|
| delivery_customs_fee | 107 | 80 | 80 | 7.52 |
| family_emergency | 107 | 79 | 80 | 7.07 |
| investment_crypto | 107 | 80 | 79 | 7.35 |
| loan_advance_fee | 107 | 80 | 80 | 7.62 |
| virtual_kidnapping | 107 | 79 | 79 | 6.92 |
| bank_impersonation | 106 | 80 | 73 | 6.86 |
| extortion_threat | 106 | 80 | 80 | 6.69 |
| government_impersonation | 106 | 79 | 80 | 7.51 |
| job_offer | 106 | 79 | 79 | 7.41 |
| payment_app_support | 106 | 80 | 80 | 6.76 |
| prize_lottery | 106 | 80 | 80 | 7.43 |
| romance_scam | 106 | 79 | 80 | 6.96 |
| tech_support | 106 | 80 | 80 | 7.49 |
| telecom_sim | 106 | 79 | 80 | 6.74 |
| debt_collection_fake | 105 | 80 | 79 | 7.15 |

## Stories (scenario ids) per class

| class | stories used | min dialogues per story | median | max |
|---|---:|---:|---:|---:|
| fraud | 120 | 12 | 13 | 14 |
| legit | 120 | 9 | 10 | 10 |
| legit_hard | 120 | 3 | 10 | 10 |

## Victim behaviour

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| compliant | 1,921 | 49.08 | 230 |
| hesitant | 1,184 | 34.69 | 264 |
| resistant | 525 | 15.40 | 264 |
| hangs_up | 347 | 8.33 | 216 |

## Tactics (fraud)

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| urgency | 913 | 27.49 | 271 |
| authority | 774 | 22.92 | 267 |
| secrecy_isolation | 648 | 19.57 | 272 |
| fear_threat | 642 | 19.74 | 277 |
| trust_building | 576 | 17.33 | 271 |
| reward | 571 | 17.23 | 272 |
| technical_confusion | 535 | 15.79 | 266 |

## Target data

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| none | 2,383 | 59.41 | 224 |
| money_transfer | 1,105 | 33.94 | 276 |
| link_click | 359 | 11.02 | 276 |
| card_number | 306 | 9.30 | 274 |
| national_id | 288 | 8.80 | 275 |
| password_pin | 172 | 4.96 | 260 |
| otp_code | 158 | 4.17 | 238 |
| remote_access_install | 91 | 2.93 | 290 |

## Plot device (fraud)

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| partial_true_data | 217 | 6.34 | 263 |
| multi_stage_ask | 212 | 6.43 | 273 |
| failed_first_attempt | 207 | 6.47 | 281 |
| linear | 198 | 5.93 | 269 |
| small_talk_first | 194 | 6.12 | 284 |
| callback_deflect | 192 | 5.74 | 269 |
| misunderstanding_reexplain | 188 | 5.58 | 267 |
| supervisor_joins | 186 | 5.48 | 265 |

## Caller gender

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| female | 2,003 | 53.82 | 242 |
| male | 1,974 | 53.68 | 245 |

## Victim age band

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| 18-29 | 1,054 | 27.39 | 234 |
| 65+ | 994 | 27.46 | 249 |
| 30-49 | 981 | 26.67 | 245 |
| 50-64 | 948 | 25.97 | 247 |

## Region

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| lima | 1,032 | 28.14 | 245 |
| andes_sur | 989 | 26.53 | 241 |
| amazonia | 981 | 25.90 | 238 |
| costa_norte | 975 | 26.93 | 249 |

## Formality

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| informal | 1,355 | 36.50 | 242 |
| formal | 1,335 | 37.03 | 250 |
| neutral | 1,287 | 33.97 | 238 |

## Length band

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| medium | 1,775 | 40.04 | 203 |
| long | 1,330 | 57.06 | 386 |
| short | 872 | 10.40 | 107 |

## Split

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| train | 1,992 | 54.42 | 246 |
| test | 998 | 27.08 | 244 |
| dev | 987 | 26.01 | 237 |

## Identity check requested (genuine calls)

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| none | 2,256 | 55.38 | 221 |
| non_secret | 127 | 4.03 | 286 |

## Generator model

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| gemini-3.5-flash-lite | 3,977 | 107.50 | 243 |

## Prompt version

| value | dialogues | est. hours | mean words |
|---|---:|---:|---:|
| p9 | 3,977 | 107.50 | 243 |

## Length distributions (all classes unless stated)

| metric, scope | n | min | p10 | median | mean | p90 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| turns per dialogue, all | 3,977 | 4 | 7 | 13 | 15.2 | 26 | 42 |
| turns per dialogue, fraud | 1,594 | 5 | 7 | 13 | 15.6 | 27 | 42 |
| turns per dialogue, legit | 1,194 | 5 | 7 | 14 | 15.1 | 25 | 35 |
| turns per dialogue, legit_hard | 1,189 | 4 | 7 | 13 | 14.8 | 25 | 37 |
| words per dialogue, all | 3,977 | 57 | 103 | 216 | 243.3 | 428 | 774 |
| words per dialogue, fraud | 1,594 | 66 | 109 | 236 | 271.5 | 497 | 774 |
| words per dialogue, legit | 1,194 | 57 | 91 | 185 | 210.1 | 352 | 600 |
| words per dialogue, legit_hard | 1,189 | 64 | 107 | 213 | 238.7 | 408 | 636 |
| estimated seconds per dialogue, all | 3,977 | 23 | 41 | 86 | 97.3 | 171 | 310 |
| estimated seconds per dialogue, fraud | 1,594 | 26 | 44 | 94 | 108.6 | 199 | 310 |
| estimated seconds per dialogue, legit | 1,194 | 23 | 36 | 74 | 84.0 | 141 | 240 |
| estimated seconds per dialogue, legit_hard | 1,189 | 26 | 43 | 85 | 95.5 | 163 | 254 |
| words per turn, all | 60,530 | 1 | 7 | 16 | 16.0 | 24 | 141 |
| words per turn, fraud | 24,933 | 1 | 8 | 18 | 17.4 | 25 | 141 |
| words per turn, legit | 18,057 | 1 | 5 | 14 | 13.9 | 21 | 48 |
| words per turn, legit_hard | 17,540 | 1 | 6 | 16 | 16.2 | 25 | 79 |
| words per turn, caller | 29,512 | 1 | 10 | 18 | 18.3 | 26 | 141 |
| words per turn, callee | 31,018 | 1 | 3 | 14 | 13.8 | 21 | 79 |

## Vocabulary and lexical diversity

Tokens are accent-folded lower-case alphanumeric word tokens, both speakers. MATTR window 500; `distinct-n (sample)` uses 500 dialogues per scope drawn by a fixed hash, so it is comparable across snapshots; `mean pairwise similarity` is the mean word-2-gram Jaccard of mean word-2-gram Jaccard over all pairs or 20000 sampled pairs.

| scope | tokens | types | TTR | MATTR-500 | distinct-2 (sample) | mean pairwise similarity |
|---|---:|---:|---:|---:|---:|---:|
| all | 966,488 | 13,084 | 0.0135 | 0.522 | 0.352 | 0.025 |
| fraud | 432,616 | 8,079 | 0.0187 | 0.505 | 0.293 | 0.034 |
| legit | 250,384 | 8,148 | 0.0325 | 0.524 | 0.376 | 0.024 |
| legit_hard | 283,488 | 6,939 | 0.0245 | 0.518 | 0.315 | 0.033 |

Dialogues of the same story (same scenario id): mean word-2-gram Jaccard 0.061 over 20,471 pairs in 360 stories.

Corpus-wide distinct-n (not size controlled): all: d1 0.013, d2 0.166, d3 0.449; fraud: d1 0.019, d2 0.191, d3 0.469; legit: d1 0.033, d2 0.283, d3 0.608; legit_hard: d1 0.025, d2 0.226, d3 0.518.

Near-duplicates (validator definition, word 2-gram Jaccard >= 0.50): 0 pair(s) within a split, 0 across splits; 0 dialogue(s) involved (0.00%).

## Most distinctive terms per class

Weighted log-odds with an informative Dirichlet prior (z-score; positive = typical of the class). Terms are accent-folded; minimum 20 occurrences; alpha0 = 1000.

- **fraud vs the other two**: cero (43.4), no (39.4), ahora (26.9), seis (26.0), sistema (23.6), nueve (22.5), rapido (22.4), dinero (22.2), mismo (21.9), debe (21.6), numero (21.0), su (20.2), deposito (20.1), tarjeta (19.6), nadie (19.2), soles (18.9), transferencia (18.5), voy (18.4), mi (17.8), hoy (17.6)
- **legit vs the other two**: te (60.1), nos (29.2), hola (28.5), queria (27.5), chao (26.6), vemos (26.2), preocupes (23.6), entonces (23.4), llamaba (23.2), mucho (22.5), justo (22.3), igualmente (21.6), agradezco (20.7), dime (20.6), cuidate (20.5), estaba (20.4), casa (18.3), tu (18.3), listo (18.2), claro (17.8)
- **legit_hard vs the other two**: puede (29.7), oficial (27.4), revisar (22.4), nuestra (21.4), directamente (21.3), oficina (17.7), web (17.6), o (17.4), tenga (17.2), hasta (17.1), llamar (16.2), misma (15.1), comunico (14.9), en (14.4), la (14.4), informacion (14.3), acercarse (14.2), verificar (14.0), comprendo (13.8), esperamos (13.6)

Hard negatives against fraud:

- **fraud vs legit_hard**: no (32.5), cero (25.1), ahora (19.9), rapido (18.8), seis (18.4), dinero (17.6), sistema (16.6), transferencia (15.3), deposito (15.1), debe (15.1), mi (14.4), nadie (14.0), va (13.6), tarjeta (13.3), ay (13.3), mismo (13.2), hacer (12.6), soles (12.2), codigo (12.1), voy (11.9)
- **legit_hard vs fraud**: puede (23.7), hasta (23.4), oficial (22.2), gracias (21.5), revisar (20.2), tenga (20.1), en (19.7), la (19.3), claro (18.7), o (18.1), manana (17.9), entonces (17.5), directamente (17.3), nuestra (17.2), luego (17.0), oficina (16.8), perfectamente (16.3), dia (15.6), sobre (15.4), muchas (15.0)

## Slang markers (share of dialogues containing each; uses per 1,000 words)

| marker | all | fraud | legit | legit_hard |
|---|---:|---:|---:|---:|
| ahorita | 4.9% / 0.20 | 5.3% / 0.20 | 4.4% / 0.21 | 4.8% / 0.20 |
| pues | 4.9% / 0.20 | 4.8% / 0.18 | 5.0% / 0.24 | 4.9% / 0.20 |
| pe | 2.5% / 0.10 | 3.1% / 0.12 | 2.5% / 0.12 | 1.6% / 0.07 |
| nomas | 4.6% / 0.19 | 4.6% / 0.17 | 5.6% / 0.27 | 3.4% / 0.14 |
| este | 1.2% / 0.05 | 1.3% / 0.05 | 1.3% / 0.06 | 1.0% / 0.04 |
| o sea | 3.7% / 0.15 | 3.6% / 0.13 | 3.4% / 0.16 | 4.2% / 0.18 |
| ya pues | 0.1% / 0.01 | 0.1% / 0.00 | 0.2% / 0.01 | 0.1% / 0.00 |

## Generation cost

Generation cost (from `usage.jsonl`): 4,848 API calls, 10,716,130 tokens (7,907,012 prompt, 2,809,118 output), 2,694 tokens per accepted dialogue; 18.0% of calls did not yield an accepted text (rejections by reason: number_rule 201, coinage 192, word_budget 123, disclaimer 67, secret_request_in_legit 21, stage_directions 18). Indicative cost about $9.39 at $0.30 / $2.50 per million input / output tokens (price basis copied from `RUN_CORPUS.md`, not re-verified).

| call outcome | calls |
|---|---:|
| ok | 3,977 |
| rejected | 600 |
| http_429 | 263 |
| http_0 | 7 |
| max_tokens | 1 |

| rejection reason (one call can have several) | count |
|---|---:|
| number_rule | 201 |
| coinage | 192 |
| word_budget | 123 |
| disclaimer | 67 |
| secret_request_in_legit | 21 |
| stage_directions | 18 |
| real_entity | 12 |
| behavior_mismatch | 8 |
| victim_advice | 8 |
| foreign_link | 6 |
| digits_in_text | 5 |
| schema | 3 |
| verification_rule | 3 |
| signal_turn | 2 |

Per pass (`passes/pass_NN.json`; the pass in progress has no summary yet):

| pass | target | accepted | generator calls | tokens | failed-call rate | wall s | exit code |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 496 | 548 | 1,278,423 | 9.5% | 444 | 1 |
| 2 | 500 | 2 | 8 | 19,086 | 75.0% | 11 | 1 |
| 3 | 1000 | 497 | 550 | 1,292,337 | 9.6% | 461 | 1 |
| 4 | 1500 | 497 | 573 | 1,329,844 | 13.3% | 464 | 1 |
| 5 | 2000 | 305 | 424 | 842,184 | 28.1% | 492 | 4 |
| 6 | 2500 | 693 | 806 | 1,879,396 | 14.0% | 777 | 1 |
| 7 | 3000 | 475 | 608 | 1,279,046 | 21.9% | 593 | 4 |
| 8 | 3500 | 520 | 639 | 1,449,541 | 18.6% | 1098 | 1 |
| 9 | 4000 | 492 | 692 | 1,346,273 | 28.9% | 1535 | 4 |

`run_summary.json` (cumulative over completed passes): 3,977 accepted, 4,848 generator calls, 10,716,130 tokens, failed-call rate 18.0%.

# Validator-derived detail and leakage baseline

3977 dialogues, 107.5 hours of estimated speech at 150 words per minute (mean 97.3 s per dialogue), 360 of 360 stories used, validator errors: 0.

## Counts and hours per split

| split | dialogues | hours |
|---|---|---|
| train | 1992 | 54.42 |
| test | 998 | 27.08 |
| dev | 987 | 26.01 |

## Per label

| label | dialogues | hours |
|---|---|---|
| fraud | 1594 | 48.09 |
| legit | 1194 | 27.87 |
| legit_hard | 1189 | 31.53 |

## Per domain (fraud type) and label

| domain | fraud | legit | legit_hard |
|---|---|---|---|
| bank_impersonation | 106 (3.1 h) | 80 (1.9 h) | 73 (1.9 h) |
| debt_collection_fake | 105 (3.3 h) | 80 (1.7 h) | 79 (2.1 h) |
| delivery_customs_fee | 107 (3.4 h) | 80 (1.9 h) | 80 (2.2 h) |
| extortion_threat | 106 (2.8 h) | 80 (1.7 h) | 80 (2.2 h) |
| family_emergency | 107 (3.3 h) | 79 (1.8 h) | 80 (2.0 h) |
| government_impersonation | 106 (3.5 h) | 79 (1.9 h) | 80 (2.1 h) |
| investment_crypto | 107 (3.3 h) | 80 (1.9 h) | 79 (2.1 h) |
| job_offer | 106 (3.4 h) | 79 (1.9 h) | 79 (2.1 h) |
| loan_advance_fee | 107 (3.4 h) | 80 (2.0 h) | 80 (2.3 h) |
| payment_app_support | 106 (3.0 h) | 80 (1.9 h) | 80 (1.9 h) |
| prize_lottery | 106 (3.4 h) | 80 (1.8 h) | 80 (2.2 h) |
| romance_scam | 106 (3.0 h) | 79 (1.8 h) | 80 (2.1 h) |
| tech_support | 106 (3.3 h) | 80 (2.1 h) | 80 (2.1 h) |
| telecom_sim | 106 (2.9 h) | 79 (1.9 h) | 80 (2.0 h) |
| virtual_kidnapping | 107 (3.0 h) | 79 (1.8 h) | 79 (2.1 h) |

## Tactics (fraud)

| value | dialogues |
|---|---|
| urgency | 913 |
| authority | 774 |
| secrecy_isolation | 648 |
| fear_threat | 642 |
| trust_building | 576 |
| reward | 571 |
| technical_confusion | 535 |

## Target data (fraud)

| value | dialogues |
|---|---|
| money_transfer | 1105 |
| link_click | 359 |
| card_number | 306 |
| national_id | 288 |
| password_pin | 172 |
| otp_code | 158 |
| remote_access_install | 91 |

## Plot devices (fraud)

| value | dialogues |
|---|---|
| partial_true_data | 217 |
| multi_stage_ask | 212 |
| failed_first_attempt | 207 |
| linear | 198 |
| small_talk_first | 194 |
| callback_deflect | 192 |
| misunderstanding_reexplain | 188 |
| supervisor_joins | 186 |

## Region

| value | dialogues |
|---|---|
| lima | 1032 |
| andes_sur | 989 |
| amazonia | 981 |
| costa_norte | 975 |

## Formality

| value | dialogues |
|---|---|
| informal | 1355 |
| formal | 1335 |
| neutral | 1287 |

## Length band

| value | dialogues |
|---|---|
| medium | 1775 |
| long | 1330 |
| short | 872 |

## Victim behaviour per label

| behaviour | fraud | legit | legit_hard |
|---|---|---|---|
| compliant | 554 | 946 | 421 |
| hangs_up | 240 | 0 | 107 |
| hesitant | 496 | 248 | 440 |
| resistant | 304 | 0 | 221 |

## Length distributions

|  | min | p10 | median | mean | p90 | max |
|---|---|---|---|---|---|---|
| words | 57 | 103 | 216 | 243 | 428 | 774 |
| turns | 4 | 7 | 13 | 15 | 26 | 42 |

## Vocabulary

966488 tokens, 13084 types, type-token ratio 0.0135 (accent-folded lower-case word tokens).

| label | tokens | types | TTR |
|---|---|---|---|
| fraud | 432616 | 8079 | 0.0187 |
| legit | 250384 | 8148 | 0.0325 |
| legit_hard | 283488 | 6939 | 0.0245 |

## Slang markers (share of dialogues containing each; flag threshold 25%)

| marker | share | max uses in one dialogue |
|---|---|---|
| ahorita | 4.9% | 1 |
| pues | 4.9% | 1 |
| pe | 2.5% | 1 |
| nomas | 4.6% | 1 |
| este | 1.2% | 1 |
| o sea | 3.7% | 1 |
| ya pues | 0.1% | 1 |

Flagged: none

## Openings

730 distinct first turns in 3977 dialogues (distinct rate 0.184). The first turn is drawn from a fixed pool by construction, so this rate is a property of the generator, not of the model.

## Near-duplicate rates (word 2-gram Jaccard >= 0.50)

Pairs within the same split: 0; pairs across splits: 0; dialogues involved: 0 (0.00%).

## Fraud signal turn

Model vs rule agreement over 1594 fraud dialogues: exact 844, within one caller turn 1259, rule found no cue 103, model earlier 316, rule earlier 331.

Position of the rule-based signal turn (basis for an early-detection metric):

|  | min | p10 | median | mean | p90 | max |
|---|---|---|---|---|---|---|
| turn index / number of turns | 0.04 | 0.26 | 0.45 | 0.47 | 0.71 | 0.93 |
| words before the signal / all words | 0.00 | 0.21 | 0.40 | 0.41 | 0.67 | 0.97 |

## Lexical-leakage baseline (naive Bayes bag of words, trained on train)


### fraud vs not-fraud, whole dialogue (train 1992 dialogues, vocabulary 9855)

| split | class | precision | recall | F1 | support / accuracy |
|---|---|---|---|---|---|
| dev | fraud | 0.966 | 0.987 | 0.976 | 397 |
| dev | not_fraud | 0.991 | 0.976 | 0.984 | 590 |
| dev | macro / accuracy |  |  | 0.980 | 0.981 |
| test | fraud | 0.934 | 0.995 | 0.964 | 398 |
| test | not_fraud | 0.997 | 0.953 | 0.974 | 600 |
| test | macro / accuracy |  |  | 0.969 | 0.970 |

Reading: Macro-F1 0.969: a trivial bag-of-words model is near perfect, so the corpus is too easy: labels are recoverable from vocabulary alone and results on it will overstate real-world detection.

### 3-class, whole dialogue (train 1992 dialogues, vocabulary 9855)

| split | class | precision | recall | F1 | support / accuracy |
|---|---|---|---|---|---|
| dev | fraud | 0.978 | 0.992 | 0.985 | 397 |
| dev | legit | 0.884 | 0.813 | 0.847 | 299 |
| dev | legit_hard | 0.828 | 0.880 | 0.853 | 291 |
| dev | macro / accuracy |  |  | 0.895 | 0.905 |
| test | fraud | 0.941 | 0.997 | 0.968 | 398 |
| test | legit | 0.918 | 0.820 | 0.866 | 300 |
| test | legit_hard | 0.828 | 0.850 | 0.839 | 300 |
| test | macro / accuracy |  |  | 0.891 | 0.900 |

Reading: Macro-F1 0.891: strong lexical shortcuts. A trivial model already does well; treat headline accuracies on this corpus with caution.

### fraud vs not-fraud, caller turns only (train 1992 dialogues, vocabulary 7967)

| split | class | precision | recall | F1 | support / accuracy |
|---|---|---|---|---|---|
| dev | fraud | 0.973 | 0.990 | 0.981 | 397 |
| dev | not_fraud | 0.993 | 0.981 | 0.987 | 590 |
| dev | macro / accuracy |  |  | 0.984 | 0.985 |
| test | fraud | 0.963 | 0.987 | 0.975 | 398 |
| test | not_fraud | 0.992 | 0.975 | 0.983 | 600 |
| test | macro / accuracy |  |  | 0.979 | 0.980 |

Reading: Macro-F1 0.979: a trivial bag-of-words model is near perfect, so the corpus is too easy: labels are recoverable from vocabulary alone and results on it will overstate real-world detection.

### 3-class, caller turns only (train 1992 dialogues, vocabulary 7967)

| split | class | precision | recall | F1 | support / accuracy |
|---|---|---|---|---|---|
| dev | fraud | 0.963 | 0.987 | 0.975 | 397 |
| dev | legit | 0.900 | 0.816 | 0.856 | 299 |
| dev | legit_hard | 0.835 | 0.887 | 0.860 | 291 |
| dev | macro / accuracy |  |  | 0.897 | 0.906 |
| test | fraud | 0.973 | 0.977 | 0.975 | 398 |
| test | legit | 0.877 | 0.807 | 0.840 | 300 |
| test | legit_hard | 0.820 | 0.880 | 0.849 | 300 |
| test | macro / accuracy |  |  | 0.888 | 0.897 |

Reading: Macro-F1 0.888: strong lexical shortcuts. A trivial model already does well; treat headline accuracies on this corpus with caution.

### Top 20 most discriminative tokens per class (3-class, whole dialogue)

- **fraud**: perdera (4.96), liberar (4.33), escucheme (4.30), mantengase (3.98), apurese (3.91), dicta (3.75), vacante (3.72), virus (3.69), exclusivo (3.67), expiracion (3.60), apure (3.55), detectado (3.54), escuchame (3.50), conectapc (3.43), indispensable (3.43), quedese (3.40), dieciseis (3.35), herencia (3.30), retenida (3.30), corre (3.29)
- **legit**: partido (4.44), rico (4.37), sabados (4.26), proyector (4.22), abrazo (4.13), consultarte (4.08), domingo (4.03), apuesta (3.98), primo (3.98), probar (3.98), examen (3.93), consejo (3.87), postre (3.87), preguntarte (3.87), informe (3.81), aeropuerto (3.75), caliente (3.68), cumpleanos (3.60), saludos (3.60), experiencia (3.56)
- **legit_hard**: acercandose (4.07), electoral (3.68), nacimiento (3.56), suministro (3.56), audiencia (3.52), marcar (3.46), detallado (3.41), fraccionamiento (3.41), sobregiro (3.41), aerolinea (3.33), desalojo (3.33), novecientos (3.25), acercarse (3.16), acercarte (3.15), decide (3.15), marzo (3.15), presentado (3.15), aclaracion (3.12), pedimos (3.10), asistir (3.04)

## Style monitors

Alternation violations: 0 turns in 0 dialogues. legit_hard with volunteered disclaimer: 22 of 1189. Fraud dialogues ending in a victim refusal: 341 of 1594. Dialogues with invented -azo/-ote words: 0; with number-rule violations: 0.
