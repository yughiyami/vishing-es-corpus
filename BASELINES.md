# Alternative detection recipes: baseline suite

Status: **final**, computed on the frozen corpus `corpus_v1/dialogues.jsonl` (3,977 dialogues, sha256
`8b2df963717e0032ae6eaaab8433d73c32094f050323e236595b41fb28494a7d`, freeze date 2026-11-28). Everything re-runs on
another file with the same command; no count is hard-coded.

Task: binary detection, fraud vs not-fraud (`legit` + `legit_hard`), on Peruvian-Spanish synthetic call transcripts.

## What already existed (extended, not duplicated)

| existing | what it does | what this suite adds |
|---|---|---|
| `corpus/sampling.py` `build_split_table` | taxonomy-salted story split (4/2/2 stories per label x domain), stored in each record's `split` field | seeded benchmark split with the same group unit, plus a held-out "unseen family" test set, id files and a leakage report |
| `tools/stats.py` | naive-Bayes bag-of-words leakage canary on the native split (whole dialogue and caller turns) | tuned recipes R0-R4, CIs, per-negative-type FPR, McNemar, probes, early detection, WER curve |
| `tools/validate.py` / `corpus/checks.py` | near-duplicate pairs (word 2-gram Jaccard), story/cell straddle check on the native split | reused (`checks.near_duplicate_pairs`, `normalise_tokens`) for the cross-split near-duplicate rate |
| `tools/signal_eval.py`, `first_fraud_signal_turn_*` | fraud-cue turn heuristic | not used by the baselines (it is a heuristic, not ground truth) |

## Protocol

**Groups and splits** (`baselines/splits.py`). The grouping unit is the *story* `(label, domain, scenario_id)`
(360 stories in taxonomy 2.2.0, all used in `corpus_v1`). The schema has no persona or generator-run field, so story
is the finest real group; cell (`scenario.cell`) and `scenario_id` are checked as well. Seed 13. Within each
`(label, domain)` stratum the stories are ranked by a seeded SHA-256 and cut by quantile (dev 25 %, test 25 % of the
stories, at least one each), which gives class-stratified splits whose assignment does not depend on how many
dialogues each story has. Three whole domains (families) are held out entirely as `test_unseen_family`:
extortion_threat, payment_app_support, romance_scam (chosen by the same seeded hash). That leaves 288 stories (12
domains x 3 labels x 8) for train/dev/test (144 / 72 / 72 stories) and 72 stories in the held-out families. Fictional
names come from small pools and are not a controlled group (reported as informational).

**These benchmark splits are not the corpus' native `split` field.** The native split (story-level 4/2/2 per label x
domain, salted hash from `taxonomy.yaml`, all 15 domains in every split) is recorded in each dialogue and is used by
the validator and by the naive-Bayes canary of `tools/stats.py`. The baseline tables use only the benchmark splits
above (id files in `results/baselines_v1/splits/`). The two assignments are independent: only 109 of the 288 seen-family
stories (38 %, about what chance gives) have the same split in both. Both are group-disjoint at story and cell level
(see Leakage below).

**Preprocessing.** Every recipe sees accent-folded, lower-cased word tokens without punctuation
(`checks.normalise_tokens`), i.e. an ASR-like transcript. Both speakers are included unless a probe says otherwise.

**Recipes.** All are fitted on train; hyper-parameters and the alarm threshold are chosen on dev only (best dev F1 of
fraud; ties by dev AUROC, then grid order; threshold = middle of the plateau of F1-optimal cuts).

| id | recipe | tuned on dev |
|---|---|---|
| R0 | majority class of train | none |
| R1 | transparent keyword rule: top-k unigrams by smoothed document-level log-odds towards fraud (train only, df >= 5); score = number of distinct lexicon terms present | k in {5,10,20,40,80}, alarm threshold |
| R2 | TF-IDF word 1-2-grams + logistic regression | C in {0.1,1,10,100}, threshold |
| R3 | TF-IDF char_wb 3-5-grams + linear SVM | C in {0.01,0.1,1,10}, threshold |
| R4 | frozen `paraphrase-multilingual-MiniLM-L12-v2` (local Hugging Face cache, offline mode forced, nothing downloaded), mean of per-turn vectors, standardised, logistic regression | C in {0.01,0.1,1,10}, threshold |

Not run: LLM zero/few-shot (API quota is reserved for corpus generation) and fine-tuned encoders.

**Reporting.** Precision, recall, F1 (fraud), macro-F1 (fraud and not-fraud F1), FPR on `legit` and, separately, on
`legit_hard`, AUROC (score recipes). 95 % percentile bootstrap CIs, **1,000 resamples of dialogues, seed 13**, the
same resample indices for every recipe. McNemar exact two-sided test between adjacent recipes (R0-R1, R1-R2, R2-R3,
R3-R4) on the binary decision; no multiplicity correction (with Holm over the four test-set comparisons the
conclusions do not change). The test split is scored once per recipe for the main table; probes, early detection and
the WER curve re-use the frozen dev-selected models (probes refit the same recipe on transformed train/dev) and never
feed back into a selection.

**Probes** (refit and scored on the same view): first turn only; first caller turn only; callee turns only; caller
turns only; digits and spelled-out numbers masked to `num`, fictional names to `nombre`, organisations to `org`;
label shuffle (train and dev labels permuted, 5 permutations, seeds 7-11, test labels true).

**Early detection.** Frozen models score the first 10 %...100 % of the turns (ceil, at least 1 turn) of each test
dialogue. *Snapshot*: classify the prefix with the fixed threshold. *Cumulative*: the alarm stays on once any prefix
up to that fraction crossed the threshold (so its recall is monotone and its FPR accumulates).

**WER curve.** Word errors are injected into the test split only (clean train/dev/threshold): exactly
`round(WER x words)` edits per dialogue, 60 % substitutions / 25 % deletions / 15 % insertions (an assumed ASR-like
profile), substitutions and insertions drawn frequency-weighted from the train vocabulary (random words, not real ASR
confusions), insertions never placed next to a deletion or equal to a neighbour. Per-dialogue seeded RNG (seed 13).
Measured Levenshtein WER on 60 test dialogues matches the target within 0.012.

## Reproduce

```
python tools/run_baselines.py --corpus corpus_v1/dialogues.jsonl --out results/baselines_v1
python -m unittest discover -s tests
```

Needs scikit-learn and numpy for R2-R4 (R0/R1 are pure standard library); R4 additionally needs sentence-transformers,
torch and the model already cached locally (`--embeddings off` skips it, `--embeddings PATH` points to another local
sentence-transformers directory). Wall time for the final run: about 45 minutes on a loaded CPU, most of it the R4
embeddings and the leakage report (without R4: a few minutes). The command refuses to write inside the corpus directory
and only reads the corpus.

The numbers below were produced with `--corpus corpus_v1/dialogues.jsonl` on the final file (3,977 dialogues, sha256
`8b2df963717e0032ae6eaaab8433d73c32094f050323e236595b41fb28494a7d`; recorded in `results/baselines_v1/results.json`
under `meta.corpus`).

**Stale input copy.** `results/baselines_v1/input_snapshot/dialogues.jsonl` is a byte copy taken from the first,
preliminary run while generation was still appending: 2,829 dialogues, sha256
`1d1ff2b7a1e346964e64187e8f33a5fe07c7573121021fa6e70b5481dfbb7642`. It does **not** match the final corpus and no
number in this document comes from it; it can be deleted (kept only so that the preliminary run stays reproducible).

Environment: Python 3.13.14, Windows 11 AMD64, scikit-learn 1.9.0, numpy 2.4.6, scipy 1.18.0, torch 2.12.1,
sentence-transformers 5.6.0, transformers 5.12.1 (`results/baselines_v1/environment.json`).

Outputs in `results/baselines_v1/`: `results.json` (everything), `tables.md`, `csv/` (`main_results`, `mcnemar`,
`probes`, `label_shuffle_repeats`, `early_detection`, `early_first_alarm`, `wer_curve`: point, lower, upper per
metric, ready for figures), `splits/*_ids.txt` + `manifest.json`, `leakage_report.{json,md}`, `lexicon_R1.txt`,
`predictions_test.csv`, `environment.json`.

## Results on the final corpus (3,977 dialogues)

Source of every number: `results/baselines_v1/tables.md` and `results.json` (point estimates and CIs per cell in
`csv/`). Corpus sha256 `8b2df963...94a7d` (full hash above).

Splits (benchmark splits, not the native `split` field): train 1,585 / dev 799 / test 796 (317 fraud, 239 legit, 240
legit_hard) / test_unseen_family 797 (318 / 239 / 240).

### Leakage

Groups straddling two benchmark splits: story 0 of 360, cell 0 of 1,638, scenario_id 0 of 360 (the corpus' own `split`
field also 0). Domains are shared by design (12 of 15 appear in train, dev and test; the other 3 are the held-out
families). Word-2-gram Jaccard near-duplicates: 0 pairs at >= 0.5 and at >= 0.7 anywhere in the corpus, so the
cross-split near-duplicate rate is 0 % (generation-time dedup works; this also means the check cannot detect
paraphrase-level leakage). Informational: 98 % of test caller names, 97 % of callee names and 100 % of organisation
names also occur in train (small fictional pools, see limits).

### Main table, test (seen families), 95 % bootstrap CI

| recipe | Precision | Recall | F1 (fraud) | Macro-F1 | FPR legit | FPR legit_hard | AUROC |
|---|---|---|---|---|---|---|---|
| R0 majority | 0.000 | 0.000 | 0.000 | 0.376 [0.363, 0.389] | 0.000 | 0.000 | 0.500 |
| R1 keyword rule | 0.880 [0.842, 0.915] | 0.833 [0.790, 0.872] | 0.856 [0.824, 0.885] | 0.882 [0.857, 0.905] | 0.059 [0.032, 0.093] | 0.092 [0.055, 0.130] | 0.899 [0.876, 0.920] |
| R2 word TF-IDF + LR | 0.994 [0.983, 1.000] | 0.978 [0.961, 0.993] | 0.986 [0.975, 0.995] | 0.988 [0.980, 0.996] | 0.000 [0.000, 0.000] | 0.008 [0.000, 0.021] | 1.000 [0.999, 1.000] |
| R3 char TF-IDF + SVM | 0.981 [0.965, 0.994] | 0.984 [0.969, 0.997] | 0.983 [0.971, 0.992] | 0.986 [0.976, 0.993] | 0.004 [0.000, 0.014] | 0.021 [0.004, 0.041] | 0.999 [0.999, 1.000] |
| R4 MiniLM embeddings + LR | 0.972 [0.952, 0.987] | 0.968 [0.949, 0.986] | 0.970 [0.956, 0.982] | 0.975 [0.964, 0.985] | 0.021 [0.004, 0.043] | 0.017 [0.004, 0.036] | 0.995 [0.991, 0.997] |

McNemar exact (test, binary decision): R0-R1 p = 5e-44 (only R0 right 36, only R1 right 264); R1-R2 p = 3e-21 (3 vs
83); R2-R3 p = 0.75 (6 vs 4, not distinguishable); R3-R4 p = 0.15 (16 vs 8, not distinguishable on the seen families).

Held-out families (`test_unseen_family`, 797 dialogues): F1 R1 0.696 [0.655, 0.734] (FPR legit_hard 0.342 [0.289,
0.406]); R2 0.989 [0.980, 0.996]; R3 0.987 [0.978, 0.995]; R4 0.941 [0.920, 0.960] (FPR legit_hard 0.037). McNemar on
this set: R1-R2 p = 4e-55; R2-R3 p = 1; R3-R4 p = 2e-6 (R3 better). The drop on unseen families is large for the
keyword rule (F1 0.856 to 0.696) and moderate for the embedding model (0.970 to 0.941); the word and char TF-IDF
recipes do not drop at all (0.989 and 0.987 vs 0.986 and 0.983, CIs overlap). This is a ceiling effect, see limits.

### Shortcut and leakage probes (test; AUROC / macro-F1)

| input | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| full dialogue | 0.899 / 0.882 | 1.000 / 0.988 | 0.999 / 0.986 | 0.995 / 0.975 |
| first turn only | 0.476 / 0.285 | 0.474 / 0.287 | 0.505 / 0.287 | 0.505 / 0.290 |
| first caller turn only | 0.667 / 0.285 | 0.789 / 0.633 | 0.788 / 0.607 | 0.751 / 0.588 |
| callee turns only | 0.793 / 0.771 | 0.997 / 0.969 | 0.993 / 0.953 | 0.978 / 0.912 |
| caller turns only | 0.958 / 0.886 | 0.999 / 0.986 | 0.999 / 0.982 | 0.996 / 0.969 |
| numbers and names masked | 0.896 / 0.881 | 1.000 / 0.995 | 1.000 / 0.983 | 0.996 / 0.969 |

The first turn is at chance (it is drawn from a fixed pool by construction). **The callee's turns alone carry almost
all the signal**: with the caller silent, R2 reaches F1 0.962, macro-F1 0.969, AUROC 0.997 [0.994, 0.998] and FPR on
legit_hard 0.050; R3 0.943 / 0.953 / 0.993; R4 0.895 / 0.912 / 0.978. A detector does not need to hear the scammer, so
the victim's side of the call (what is asked of them, what they say back) is itself a strong shortcut in this
generator. **Masking numbers and names does not hurt** (digits and spelled-out number words go to `num`, fictional
names to `nombre`, organisations to `org`): R2 F1 0.994 vs 0.986, R3 0.980 vs 0.983, R4 0.962 vs 0.970, R1 0.853 vs
0.856, all within the CIs. So the number-word cue (spelled-out digits are the most frequent fraud-specific terms,
`cero` is rank 1 and `seis`, `nueve` are in the top 20 of `results/stats_v1/distinctive_terms.csv`) is not what the
bag-of-words models rely on alone: the same signal is carried redundantly by other vocabulary. Label shuffle (train
and dev labels permuted, 5 permutations, seeds 7-11, test labels true): mean macro-F1 0.285-0.304 (vs 0.975-0.988)
with mean FPR on legit_hard 0.976-1.000, i.e. the models degenerate to "alarm on everything"; mean AUROC 0.51-0.54. A
single shuffled model can show AUROC far from 0.5 (R2 range 0.38-0.79, R3 0.32-0.80) because the classes are almost
linearly separable in bag-of-words space, so a random direction is often far from chance in either direction; the mean
is the sanity statistic.

### Early detection (test, frozen models; snapshot F1 / cumulative recall)

| turns seen | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| 20 % | 0.15 / 0.08 | 0.14 / 0.07 | 0.23 / 0.14 | 0.40 / 0.31 |
| 50 % | 0.58 / 0.42 | 0.77 / 0.63 | 0.78 / 0.68 | 0.76 / 0.74 |
| 80 % | 0.80 / 0.74 | 0.98 / 0.97 | 0.96 / 0.97 | 0.93 / 0.98 |
| 100 % | 0.86 / 0.83 | 0.99 / 0.98 | 0.98 / 0.99 | 0.97 / 0.99 |

Median fraction of turns at which the cumulative alarm first fires on fraud calls: R1 0.50, R2 0.50, R3 0.40, R4 0.40
(never alarmed: 16.7 %, 2.2 %, 1.3 %, 0.9 %). The cumulative alarm accumulates false alarms on legit_hard, most for R4
(cumulative FPR 0.229 at 100 %, vs 0.021 for R2, 0.067 for R3, 0.092 for R1). CIs for every cell are in
`csv/early_detection.csv`.

### ASR-noise robustness (test only; F1 / FPR legit_hard)

| WER | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| 0 % | 0.856 / 0.092 | 0.986 / 0.008 | 0.983 / 0.021 | 0.970 / 0.017 |
| 10 % | 0.788 / 0.179 | 0.986 / 0.008 | 0.976 / 0.033 | 0.945 / 0.054 |
| 20 % | 0.761 / 0.250 | 0.982 / 0.008 | 0.970 / 0.037 | 0.932 / 0.050 |
| 30 % | 0.709 / 0.254 | 0.968 / 0.004 | 0.958 / 0.029 | 0.908 / 0.087 |
| 40 % | 0.691 / 0.371 | 0.946 / 0.013 | 0.956 / 0.021 | 0.896 / 0.117 |
| 50 % | 0.677 / 0.338 | 0.922 [0.898, 0.941] / 0.004 | 0.921 [0.896, 0.943] / 0.046 | 0.846 [0.815, 0.874] / 0.108 |

F1 of R2/R3 stays at or above 0.95 up to 30 % WER, driven by recall loss (R2 recall 0.978 to 0.858 at 50 %, R3 0.984 to
0.899) while their FPRs stay flat. The lexicon rule and the embedding model lose precision instead: R1 FPR on
legit_hard 0.092 to 0.338, R4 0.017 to 0.108. Remember that the injected errors are random word edits, not real ASR
confusions (see limits). Full CIs for F1, recall and both FPRs are in `tables.md` and `csv/wer_curve.csv`.

## Limits

- Synthetic text from one LLM (`gemini-3.5-flash-lite`, prompt p9); no real calls, no audio, no human validation of
  labels yet. Real ASR errors are not random word swaps; the WER curve measures robustness to a stylised error
  model, not to a real recogniser.
- Ceiling effect: word and char TF-IDF reach F1 0.98-0.99 and AUROC about 1.0 on seen and held-out families, so
  differences among R2, R3 and the (absent) unseen-family drop are within noise. LLM-generated text is separable by
  style and topic vocabulary; these numbers are not evidence of real-world detection performance.
- Callee-only shortcut: the victim's turns alone give R2 AUROC 0.997 and F1 0.962 (see probes).
- Held-out families remove whole domains but all domains share the generator, templates and openings.
- Story-level grouping is the finest group the schema records; stories of the same domain remain related across
  splits by design. Near-duplicate rate is 0 at Jaccard >= 0.5, which does not rule out paraphrase-level overlap.
  Fictional names and organisations are drawn from small pools shared across splits (98 % / 97 % / 100 % of test
  values also occur in train).
- Hyper-parameter grids are small and fixed; R4 uses one frozen model with per-turn mean pooling (no fine-tuning, no
  second model). The R1 threshold and lexicon size are tuned on dev, so R1 is "transparent", not "untuned".
- Label-shuffle check: 5 permutations only; single runs are noisy (see above).
- No LLM zero-shot recipe (R6/R7 of the evaluation plan) and no fine-tuned encoder (R5) yet.
- History: the first run of this suite used a preliminary 2,829-dialogue snapshot while generation was still running;
  those numbers (for example a significant R3-R4 difference on the seen test set, p = 0.008) are superseded by this
  section. In the final run R3 and R4 are not distinguishable on the seen families (p = 0.15) and R3 is clearly better
  on the held-out families (p = 2e-6).
