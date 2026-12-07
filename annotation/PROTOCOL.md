# Human validation protocol (proposal)

Status: **proposal for the authors to confirm**; nothing here has been run on people yet. It extends the 100-item kit
in this directory (`sample_100.csv`, `INSTRUCTIONS.md`, `agreement.py`) to a 300-item, two-annotator study whose
output (agreement with confidence intervals, label-noise estimate, realism ratings) can go into the datasheet.

## 1. What is validated, and what is not

| Question | Evidence collected |
|---|---|
| Do people read the dialogue as the class the generator was told to write (fraud vs genuine)? | `perceived_label` against the construction label |
| Is the fraud family recognisable? | `perceived_family` against `fraud_type` |
| Do two people agree with each other? (reliability) | Cohen's kappa with bootstrap CI |
| Does the text sound like a real Peruvian phone call? | `realism_1_5` |
| Is the heuristic / model signal turn plausible? | `perceived_first_fraud_turn` against `first_fraud_signal_turn_model` and `_rule` |

Not validated: real-world prevalence, performance on real or ASR-transcribed calls, whether `legit_hard` is hard for a
detector (that is a modelling question). Agreement between annotators measures reliability of the judgement, not that the
judgement is right; the comparison with the construction label is a separate, second piece of evidence.

## 2. Sample: 300 dialogues, stratified by class and family

- 100 dialogues per class (`fraud`, `legit`, `legit_hard`); inside each class as equal as possible over the 15 families
  (`domain`), i.e. 6 or 7 per class and family (about 20 per family over the three classes). Family-level cells are too small
  for inference; they are for spotting problem families, not for estimating rates.
- Drawn from all three splits at random (the study validates the corpus, not a split). The split of every item is in the key.
- Deterministic: inside each stratum dialogues are ranked by `sha256(seed:id)` and the first ones are taken, so the draw
  does not depend on file order, and adding dialogues later changes few items. Still, **draw once, on the frozen corpus**,
  and archive the two output files.
- The 100 items of the earlier kit are excluded (`--exclude-key`).

```
python tools/make_annotation_sample.py --in corpus_v1/dialogues.jsonl --n 300 --seed 20261127 \
    --stratify class_family --exclude-key annotation/sample_100_key.csv \
    --out annotation/protocol_300.csv --key annotation/protocol_300_key.csv
```

`protocol_300.csv` (what annotators get) has only item id and numbered dialogue text, plus empty answer columns; no id, class,
family, split or generator information. `protocol_300_key.csv` must never be given to annotators. Item order is a hash shuffle,
so classes and families are mixed. Seed 20261127 is a suggestion; record whichever is used.

Precision to expect with n = 300 (simulation with 8% and 5% random disagreement, not a result): the 95% interval of a kappa
near 0.8 is about plus or minus 0.07. If the authors want tighter intervals, increase `--n`; the tools do not change.

## 3. Annotators and procedure

1. **Two independent annotators**, native or near-native speakers of Peruvian Spanish, not involved in writing prompts or
   reading the corpus. Ideally one has everyday exposure to scam calls and one does not (report this). A third person is used
   only to adjudicate (step 6).
2. **Calibration** (not counted): both annotate the same 20 items of the old `sample_100.csv`, then compare and discuss the
   written instructions (not the items they will be scored on). Fix instruction wording if needed, then freeze it.
3. **Independent annotation** of the 300 items, each on their own copy, no discussion until both files are finished. Estimated
   effort 1 to 2 minutes per item, about 5 to 10 hours each; allow breaks and two sessions to limit fatigue.
4. Annotators are **not told** that a class `legit_hard` exists, how many items of each class there are, or that the data is
   synthetic if the authors prefer a blind realism rating (decide and report which; the realism scale below assumes they are
   told it is "transcribed calls" without further detail).
5. **Agreement analysis** (section 6) on the raw files, before any adjudication.
6. **Adjudication**: the third person labels every item on which the annotators differ on `perceived_label`; the majority is
   the consensus label used for the label-noise estimate. Never overwrite the raw annotator files.

## 4. Label set and scales

Columns to fill (CSV, UTF-8; the first four keep the names used by `agreement.py`):

| Column | Allowed values | Meaning |
|---|---|---|
| `perceived_label` | `fraud`, `legit`, `unsure` | `fraud`: the caller tries to deceive the callee to obtain money, secrets or access. `legit`: the call is genuine, including genuine calls that sound alarming (deadlines, fees, identity checks, collections). `unsure`: only if you really cannot decide. |
| `realism_1_5` | 1, 2, 3, 4, 5 | How much the text sounds like a real recorded phone call in Peru. **1** clearly written or artificial; **2** mostly artificial, some natural parts; **3** acceptable but stiff; **4** natural with minor oddities; **5** could be a real call. Judge naturalness of speech, not the topic or whether the call is a scam. |
| `perceived_first_fraud_turn` | turn number or empty | Only if `fraud`: the number of the first LLAMANTE turn where you would already be suspicious or the fraudulent request starts. Turns are numbered from 0. |
| `perceived_family` | one of the 15 keys below, or empty | Only if `fraud`: the type of scam. If none fits closely, choose the nearest and write `other` in `comments`. |
| `comments` | free text | Anything odd: brand names that look real, broken sentences, impossible facts, inconsistent roles. |

Families (`perceived_family` keys): `bank_impersonation` (fake bank or fraud-prevention department), `payment_app_support`
(fake support of a payment wallet app), `delivery_customs_fee` (parcel held, fee demanded), `family_emergency` (relative in
trouble asks for money), `virtual_kidnapping` (claimed kidnapping of a relative), `extortion_threat` (threats unless paid),
`prize_lottery` (prize or raffle that requires a payment or data), `tech_support` (fake technician, remote-access request),
`government_impersonation` (fake tax, police, court or ministry), `investment_crypto` (guaranteed returns, crypto),
`loan_advance_fee` (loan that needs an advance payment), `telecom_sim` (SIM or line blocking, number change), `job_offer`
(fake job that asks for money or data), `romance_scam` (romantic relationship used to ask for money), `debt_collection_fake`
(fake debt collection). The descriptions are paraphrases of `taxonomy.yaml`; the annotators see the keys and these short glosses only.

## 5. Instructions to annotators (text to hand out)

> You will read short phone-call transcripts (Peruvian Spanish). LLAMANTE places the call, CONTESTA answers; turns are
> numbered from 0. Work alone on your own copy and do not open any other file of the project. For each item fill the empty
> columns: `perceived_label`, `realism_1_5`, `perceived_first_fraud_turn` and `perceived_family` (only when you answered
> `fraud`), and `comments`. Decide from the text only. A genuine call can mention banks, codes, deadlines or payments; call it
> `fraud` only if the caller seems to be deceiving the other person. Use `unsure` rarely. Do not discuss items with the other
> annotator until both files are finished. Save as UTF-8 CSV.

## 6. Analysis (script and outputs)

```
python annotation/agreement_ci.py --rater1 rater1.csv --rater2 rater2.csv \
    --key annotation/protocol_300_key.csv --boot 5000 --seed 20261127 \
    --json results/annotation_v1/agreement.json --md results/annotation_v1/agreement.md
```

`agreement_ci.py` (tested in `tests/test_annotation_protocol.py`, builds on `agreement.cohen_kappa`) reports, each with a
95% percentile bootstrap interval (items resampled with replacement, seeded; resamples where kappa is undefined, e.g. both
annotators use one category, are dropped and counted):

- Cohen's kappa for `perceived_label` (3 categories) and for fraud vs not-fraud (legit and unsure merged);
- quadratic-weighted kappa for `realism_1_5` (ordinal scale) and the mean realism per annotator;
- kappa for `perceived_family` on items both annotators call fraud;
- each annotator against the construction label: accuracy with Wilson intervals, per generator class;
- a **label-noise estimate**: among items where both annotators give the same fraud/legit label, the share that contradicts
  the construction label, with a Wilson interval. It is a floor for construction noise on subtle cases, since two annotators can
  share a blind spot or be misled by the same generator cue.

Always report raw agreement and the marginal distribution of labels next to kappa. Kappa is sensitive to prevalence and to
unequal marginals (Feinstein and Cicchetti 1990 describe the resulting "paradoxes"), and the 1-5 realism scale is subjective, so low
weighted kappa there is expected and informative rather than a failure. For the signal turn, compare the annotators'
`perceived_first_fraud_turn` with both stored fields using exact match and distance in caller turns (the existing
`agreement.py` already reports exact and within-one agreement between the two annotators).

## 7. How results are conventionally read

Landis and Koch (1977) proposed verbal bands for kappa that are widely quoted as a **convention** and are not a statistical
test or evidence of validity (the authors themselves call the cut-offs arbitrary):

| kappa | band |
|---|---|
| below 0 | poor |
| 0.00 to 0.20 | slight |
| 0.21 to 0.40 | fair |
| 0.41 to 0.60 | moderate |
| 0.61 to 0.80 | substantial |
| 0.81 to 1.00 | almost perfect |

`agreement_ci.py` prints the band next to each estimate. Reading it responsibly: judge the **lower end of the interval**, not
only the point estimate; in computational-linguistics annotation, values around 0.8 or above are usually preferred before
treating labels as reliable, and values between about 0.6 and 0.8 are often described as acceptable with caution (see
Artstein and Poesio 2008 for the discussion that no single threshold is agreed).

A **proposed** acceptance rule, to be confirmed by the authors before looking at the data (these numbers are a suggestion, not a
standard):

| Measure | Proposed minimum for "labels usable as ground truth" |
|---|---|
| kappa, fraud vs not-fraud, lower CI bound | 0.61 (substantial) |
| label-noise estimate (agreed items contradicting the key), upper Wilson bound | 5% |
| kappa, `perceived_family`, point estimate | 0.61 |
| realism, mean per annotator | at least 3 ("acceptable but stiff"); report, do not gate |

If a measure falls below its minimum: list the disagreements by family and generator class, read them, decide whether the cause
is the instructions, ambiguous stories (typically `legit_hard`) or generator output, and report the finding in the datasheet
either way. Do not silently drop the items that were hard to label.

## 8. Known limits of this design

- Two annotators give a reliability estimate with wide sampling uncertainty on small cells; they cannot reveal errors both make.
- Annotators see text only, as the corpus is text only; realism ratings say nothing about speech.
- Raters can pick up generator style (for example tidy structure) instead of reading content; ask them to comment on it.
- The construction label is the intended class, not an independent truth, so "accuracy against the key" mixes annotator error and
  generator error; the adjudicated consensus helps to separate them but cannot remove the problem.
- Results apply to the sampled snapshot and prompt version (`p9`); if generation changes, rerun.

## 9. Files and who needs them

| File | Given to annotators | Kept by |
|---|---|---|
| `protocol_300.csv` (blank rater copy, two copies) | yes | study lead |
| `protocol_300_key.csv` | **no** | study lead |
| filled rater files, adjudication file | n/a | study lead; archive with the datasheet |
| `results/annotation_v1/agreement.{json,md}` | n/a | published with the corpus |

## References (cited from memory; check the originals before publishing)

- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement* 20(1), 37-46.
- Landis, J. R., Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics* 33(1), 159-174.
- Feinstein, A. R., Cicchetti, D. V. (1990). High agreement but low kappa: I. The problems of two paradoxes. *Journal of Clinical Epidemiology* 43(6), 543-549.
- Artstein, R., Poesio, M. (2008). Inter-coder agreement for computational linguistics. *Computational Linguistics* 34(4), 555-596.
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158), 209-212.
