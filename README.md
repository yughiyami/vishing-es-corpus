# vishing-es-corpus

Synthetic corpus of **Peruvian Spanish phone-call dialogues** for research on **defensive** vishing
(phone-fraud) detection. Text only.

**Status (frozen 2026-11-28):** `corpus_v1/dialogues.jsonl` is complete: 3,977 dialogues, about 107.5 h of
speech-equivalent text (estimated from word counts at 150 words per minute; there is no audio), taxonomy 2.2.0, prompt
p9, sha256 `8b2df963717e0032ae6eaaab8433d73c32094f050323e236595b41fb28494a7d`. The validator reports 0 errors
(`corpus_v1/validation_report.json`). Generation was stopped after the 105 h target was passed. Descriptive statistics
are in `results/stats_v1/`, the baseline detection suite in `results/baselines_v1/` (see `BASELINES.md`). Human
annotation has **not** been executed yet, so labels are by construction and unverified (see Known limitations). The
repository also holds the generator with candidate reranking, the validator, tests, pilots and the annotation kit.

## Defensive-use statement

This dataset exists for **research and education on detecting and preventing phone fraud**. It must
not be used to craft, refine or run scams. Every organisation, person, phone number, ID number and
link in the corpus is **fictional** (invented names, numbers in clearly fake ranges, links only on the
reserved domain `example.com`). Real bank, telecom, government and brand names are rejected by the
generator and flagged by the validator.

## Structure

```
taxonomy.yaml                 labels, 15 domains x 3 labels x 8 stories, axes, fictional-entity pools (v2.2.0)
schema/dialogue.schema.json   JSON Schema for one record
generator/generate.py         Gemini-based generator (stdlib only): candidates, critic, rerank, resume
generator/rerank.py           critic prompt/scoring, deterministic penalties, selection; also `rerank.py score`
corpus/                       shared library: sampler + split rule, prompts (p9), checks, Gemini REST helpers
tools/validate.py             validator and report            tools/compare.py   compare several pilot sets
tools/make_annotation_sample.py   blind sample for two raters
annotation/                   sample_100.csv (blind), sample_100_key.csv (keep from raters), agreement.py, INSTRUCTIONS.md,
                              PROTOCOL.md (300-item two-annotator protocol), agreement_ci.py (kappa + bootstrap CI),
                              extra_v2_n3/ (top-up generation, seed 2, used to reach 100 items)
tests/                        unit tests (no network)
pilot_v1/                     first pilot (prompt p3, 4 stories per cell, old field names) - kept for comparison
pilot_v2_n1/                  second pilot, prompt p5, one candidate, no critic
pilot_v2_n3/                  second pilot, prompt p5, three candidates + critic rerank
pilot_v3_n1/                  third pilot, prompt p8, one candidate (p6 and p7 attempts kept as pilot_v3_n1_p6/_p7/_p8a)
pilot_comparison.md           numeric comparison of v1, v2_n1, v2_n3 and v3_n1
tools/run_checkpoints.py      checkpointed full-corpus generation with quality gates (resumable)
tools/stats.py                corpus statistics, near-duplicate rates, naive-Bayes leakage baseline, snapshot tables
pilot_v4_n1/                  confirmation pilot, prompt p9 (round 4)
RUN_CORPUS.md                 exact commands, stop conditions, cost and what to send back
baselines/ + tools/run_baselines.py   benchmark splits (group-disjoint, seeded), recipes R0-R4, shortcut probes,
                              early detection, WER curve: one command, see BASELINES.md (results in results/)
corpus_v1/                    full corpus, frozen 2026-11-28, 3,977 dialogues (see "Full corpus" below); read-only
results/stats_v1/             descriptive statistics, CSV tables and figures (tools/stats.py, tools/make_corpus_figures.py)
call_evaluation/              tables, figure data and script for the 27 recorded calls (ASR accuracy, real-time lag,
                              detection per layer); the per-session inputs are not published, see its README.md
LICENSE, LICENSE-DATA         MIT for code, CC BY 4.0 for data
```

## Generate

Python 3.10+, no third-party packages. The API key is read from `$GEMINI_API_KEY` or from a file
given with `--env-file`; it is sent only in the `x-goog-api-key` header and never printed or written.

```
python generator/generate.py --count 60 --seed 1 --out pilot_v2_n3/dialogues.jsonl \
    --mix fraud=20,legit=20,legit_hard=20 --env-file path/to/.env --concurrency 4 --candidates 3
python tools/validate.py pilot_v2_n3/dialogues.jsonl
python generator/rerank.py score --in pilot_v2_n3/dialogues.jsonl --out pilot_v2_n3/critic_scores.jsonl --env-file path/to/.env
python tools/compare.py v1=pilot_v1 v2_n1=pilot_v2_n1 v2_n3=pilot_v2_n3
python -m pytest tests        # or: python -m unittest discover -s tests
```

Options: `--candidates N` (default 3; 1 disables critic and rerank), `--critic-model`,
`--critic-thinking-level`, `--min-score`, `--min-criterion`, `--resume` (skip ids already present; scenarios
are prefix-stable so a run can be extended), `--retry-round N` (fresh API seeds when re-running failed ids),
`--dry-run`, `--thinking-level` (default `low`: `minimal` produced corrupted text on gemini-3.5-flash-lite),
`--model` (default `gemini-3.5-flash-lite`).

Logs next to `--out`: `usage.jsonl` (every generator call with tokens), `critic_usage.jsonl` (critic calls,
kept separate), `rejected.jsonl` (unusable generations with text and reasons), `dropped.jsonl` (scenarios whose
candidates all failed the critic, with the reasons), `run_summary.json` (tokens, wall time, outcomes).

## Generate-then-rerank

For each scenario the generator makes N candidates (each with its own retries). A candidate that fails the
hard checks (schema, real entities, digits, stage directions, control characters, length band, strict
caller/callee alternation, compliant victim ending in refusal, victim reciting security advice, an
un-allowed volunteered disclaimer in legit_hard) is retried and never reaches the critic. Valid candidates
are scored by a separate critic call (JSON rubric, integer 1-5): naturalness, label_fidelity, ambiguity,
no_giveaway, no_real_entities, coherence. Deterministic penalties are subtracted from the criteria mean
(length band, alternation, disclaimer, victim advice, compliant refusal, repeated opening, near-duplicate of
an already accepted dialogue in the same scenario cell). The best candidate is kept if its final score is at
least 3.5 and no criterion is below 2; otherwise the scenario is dropped and the reasons are logged. Each
accepted record stores `selection` (candidate count, chosen index, critic model, scores, penalties).
Near-duplicate and repeated-opening penalties depend on what was accepted before them, so with
concurrency > 1 the exact outcome can vary slightly between runs.

**Critic caveat.** The default critic is the same model family as the generator
(`gemini-3.5-flash-lite`, thinking level "low"). A same-model critic has self-preference bias: it tends to
prefer text that looks like its own. Its scores are a filter and a comparison aid; they **do not replace
human validation**. Use `--critic-model` to try another model.

## Label scheme (see `taxonomy.yaml`)

- `label`: `fraud` | `legit` | `legit_hard` (genuine calls that share scam vocabulary: real fraud-department
  call, collection reminder, courier with a real fee, clinic appointment, telecom retention offer, tax
  reminder). In prompt p5 legit_hard calls must be genuinely ambiguous: legitimate deadlines, fees,
  non-secret identity checks and call-back requests; a volunteered "we never ask for codes" disclaimer is
  allowed in only about 15% of them (`allow_disclaimer` in the record). They still never ask for secrets and
  offer a verifiable official channel.
- `fraud_type` (fraud) / `domain` (all): 15 domains. Each has 8 fraud, 8 legit and 8 legit_hard stories.
- `tactics` (multi-label) and `target_data` (multi-label): see the taxonomy.
- `victim_behavior`: compliant | hesitant | resistant | hangs_up. Fraud target mix 35/30/20/15 percent.
  Compliant victims really give the (fictional, spoken) data and the scammer succeeds; victims must not
  recite security advice.
- Axes: caller gender, victim age band, region, formality, length band (short 30-60 s, medium 60-120 s,
  long 120-240 s; sampling weights 1:2:1, a per-dialogue target word count is given to the model).
- **Signal turn fields.** `first_fraud_signal_turn_model` is the generator model's own annotation of the first
  caller turn with a fraud cue (resolved from a quote of the cue, falling back to its index).
  `first_fraud_signal_turn_rule` is computed by a deterministic heuristic (`corpus/checks.py: signal_cues`,
  `rule_signal_turn`): the first **caller** turn matching a lexicon of cues in one of six categories: request for a
  secret (code, password, PIN, CVV, card number, ID document or number, birth date, with a request verb), payment or
  transfer demand (payment verb near a money word, "hacer/realizar un pago", "juntar...soles", "entregar...soles"),
  threat (violence against a person or relatives, "lo mato", kidnapping, ransom, arrest, legal action, seizure,
  account/line closure or suspension in the future tense), secrecy demand (do not tell anyone, do not hang up, do not
  call the police, "si usted cuelga"), remote-access install, and link (a mention of the site together with a payment,
  data or download word, or an imperative "entre a ... example punto com" with urgency). Negated wording ("usted no
  debe abonar...") does not fire, but the conditional "si no paga..." does; first-person past payments ("le mandé...")
  and bringing a document do not fire. Null if nothing matches and for legit classes. On 55 fraud and 109 genuine
  dialogues (p8 pilot plus annotation source) the widened lexicon went from 9.1% fraud dialogues with no signal to
  0%, kept agreement with the model at 54.5% exact / 80% within one caller turn, and cut false triggers on
  legit/legit_hard from 30.3% to 10.1% (see `tools/signal_eval.py`). It remains a heuristic: it fires on 10-17% of
  genuine dialogues that contain legitimate payment or deadline wording, so it must not be used as a detector.
  **Human annotation of this field is still pending**; neither value is ground truth.

## Identity checks in genuine calls (rule, round 4)

In `legit` and `legit_hard` calls the caller never asks the callee to dictate a full DNI, card number, one-time code,
password or PIN, and the callee never recites a DNI. Identity checks use non-secret data (full name, district, last
purchase, last two digits of something) or send the callee to verify through the official channel. This is enforced
in the prompt, by a deterministic check that rejects the candidate (`checks.verification_violations`; codes
`secret_request`, `dni_request`, `dni_recited`; bringing the document to a branch is allowed), by a validator metric
(`style_warnings.verification_records`, listed per label under `verification`) and by a stop gate in
`tools/run_checkpoints.py`. Each genuine record carries `verification_requested`: `none` or `non_secret` (what the caller
asked for, detected by lexicon); it is null for fraud. A scan of the existing p8 data found 2 violations: pilot_v3_n1
(1 record, `vsh-s1-000049`: the caller asked the callee to dictate the DNI) and the annotation source (1 record,
`vsh-s9000-000063`: the callee recited a DNI); the second one was annotation item R001, replaced by
`vsh-s9001-000000` (p9) in `annotation/sample_100.csv`. The key lists it in `replaced_id`; the other 99 items are p8
output (blank `prompt_version` in the key).

## Split rule (leakage prevention)

The split is decided per **story**, never per dialogue. A scenario cell is
`label | domain | story | tactic set | target set`; a story is `(label, domain, story id)`. All
dialogues of a story, hence all dialogues of any cell, go to the same split, so near-duplicates
(same story, different sampled axes) cannot straddle train/dev/test. Inside each `(label, domain)` the
stories are ranked by a salted SHA-256 and cut by quantile: with 8 stories, **4 train, 2 dev, 2 test**
(story-level 50/25/25), so every domain and label has at least two dev and two test stories. The table
depends only on the frozen taxonomy (`split_salt`, story ids), not on seed, axes or corpus size.

*What changed in taxonomy 2.0.0:* the catalogue grew from 4 to 8 stories per (label, domain) and the dev/test
quantiles from 0.15 to 0.25. Of the 180 original stories, 145 kept their split and 35 moved (9 train to dev,
10 dev to train, 9 test to dev, 7 dev to test; no story moved between train and test). Records of
`pilot_v1/` follow the old table and are validated with `--legacy-v1`. Any change to the catalogue
re-assigns splits, so freeze `taxonomy.yaml` before releasing a version. The validator fails on any story or
cell straddling splits and on any record whose split differs from the rule.

**Two split schemes exist; do not mix them up.**

| | native split | benchmark splits |
|---|---|---|
| where | `split` field of every record (`corpus_v1`: train 1,992 / dev 987 / test 998 dialogues) | `results/baselines_v1/splits/*_ids.txt` and `manifest.json` (train 1,585 / dev 799 / test 796 / test_unseen_family 797) |
| rule | story-level, 4 / 2 / 2 stories per (label, domain), salted SHA-256 (`split_salt` in `taxonomy.yaml`), all 15 domains in every split | story-level, seeded SHA-256 (seed 13), 25 % dev and 25 % test per (label, domain), plus 3 whole domains (extortion_threat, payment_app_support, romance_scam) held out as `test_unseen_family` |
| code | `corpus/sampling.py` (`build_split_table`) | `baselines/splits.py` |
| used by | validator, `tools/stats.py` (per-split tables, naive-Bayes leakage canary) | **all tables in `BASELINES.md` / `results/baselines_v1/`** |

The two assignments are independent (only 109 of the 288 seen-family stories have the same split in both), and both
are group-disjoint at story and cell level. The baseline tables never use the native `split` field; the native one is
the default for anyone who just wants the train/dev/test the corpus ships with.

## Pilot comparison (60 scenarios, seed 1; full table in `pilot_comparison.md`)

`pilot_v1` (prompt p3) vs `pilot_v2_n1` (prompt p5, one candidate) vs `pilot_v2_n3` (p5, three candidates +
rerank). v2_n1 and v2_n3 share the same 60 scenarios; v1 has the same ids, labels and domains but different
stories and victim behaviours (the catalogue and the behaviour weights changed). All three sets were scored by
the same standalone critic (`gemini-3.5-flash-lite`, thinking low) after generation. v2_n1 has 59 of 60
dialogues: one scenario (an extortion story that asks for the callee to answer first) failed 12 generation
attempts over three `--retry-round` passes.

| metric | v1 | v2_n1 | v2_n3 |
|---|---|---|---|
| words per dialogue, mean (speech at 150 wpm) | 175 (70 s) | 228 (91 s) | 228 (91 s) |
| long-band dialogues inside the band | 75% | 100% | 100% |
| fraud ending in a victim refusal | 45% | 21% | 20% |
| legit_hard with a volunteered disclaimer | 60% | 5% | 0% |
| first turn contains "Aló" | 40% | 10% | 10% |
| dialogues with a marked interruption | 28% | 56% | 52% |
| distinct fillers per dialogue | 3.8 | 4.9 | 4.8 |
| alternation violations (dialogues) | 3% | 0% | 0% |
| signal turn: model = rule, exact / within one caller turn | 55% / 85% | 58% / 89% | 45% / 80% |
| critic mean of 6 criteria (same critic, standalone) | 4.36 | 4.74 | 4.84 |
| all tokens per accepted dialogue | 1,892 | 3,245 | 11,567 |
| wall seconds per accepted dialogue (concurrency 4) | 0.80 | 1.59 | 4.77 |

Reading it honestly. Prompt p5 plus the hard checks produced most of the improvement (length, disclaimers,
alternation, openings, interruptions, filler variety). Reranking with three candidates gave a small gain that
is real only on the critic's own scale: the paired difference of the per-dialogue critic mean is +0.10
(n3 better in 19 of 59 pairs, equal in 40, worse in none; standard error 0.02) and it appears in all six
criteria, but the critic that selected the winners is the same one that scored them (self-preference bias plus
selection effect), it is saturated (most scores are 5), and the first candidate was kept in 35 of 60
scenarios. Behavioural metrics (refusal endings, disclaimers, alternation) are the same for n1 and n3 because
the hard checks already enforce them. No human check has confirmed that n3 is better. n3 costs about 3.6x the
tokens and 3.0x the wall time of n1.

Extrapolation to 6,000 dialogues at concurrency 4 (token counts include retries and, for n3, critic calls):
n1 about 19.5M tokens (14.7M prompt, 4.8M output) and 2.7 h; n3 about 69.4M tokens (54.7M prompt, 14.7M
output) and 8.0 h. Using the standard-tier price on the official page https://aistudio.google.com/docs/pricing
(read through a page fetch: $0.30 per 1M input tokens, $2.50 per 1M output tokens for Gemini 3.5 Flash-Lite;
verify before budgeting) that is roughly $16 for n1 and $53 for n3.

An intermediate prompt version (p4) over-corrected: "bulla de carros" noise appeared in 57% of dialogues,
mishearing in 80%, and the caller spoke first in 59 of 60 calls. Prompt p5 makes the scene detail control noise
and mishearing and fixes who speaks first per scenario (75% callee first); those p4 runs are archived outside the repository layout (`.scratch/`, git-ignored) and are not part of the dataset.

## Prompt p8 (round 3): what changed and the third pilot

Changes (all covered by tests): (a) regional/colloquial markers are sparse: each scenario may use at most two
of `ahorita, pues, pe, nomás, este (filler), o sea, ya pues`, once each (none for formal speech; probability
0 / 0.2 / 0.45 for formal / neutral / informal); every other occurrence is removed or normalised by
`corpus.checks.normalise_style` (`ahorita` becomes `ahora`, the rest are deleted) and the number of edits is stored
in `generator.style_edits`. Words ending in -azo/-aza/-ote/-ota that are not on a small allowlist of real words are
rejected (`coinage_hits`; heuristic, so rare real words missing from the allowlist are false positives, and
coinages with other endings are invisible). (b) Fraud scenarios carry a deterministic `plot_device` (callback
deflected, supervisor joins, partial true data, small talk first, misunderstanding, failed first pretext,
multi-stage ask, or linear). (c) One institution per story unless it needs two; a caller never recites a DNI
(except repeating one the callee just gave); in legit and legit_hard calls nobody reads a number aloud unless
asked. (d) Reassurance wording ("no le estoy pidiendo...") is capped like disclaimers. (e) The first turn
(speaker and text) is fixed by the scenario and added by the generator, so first-speaker rejections are gone by
construction; the fraud signal turn is resolved from a quote of the cue (fallback to the model's index). Also
added: HTML-entity decoding of model text, merging of consecutive same-speaker turns (`generator.turn_merges`),
and per-record `generator.attempt` / `generator.prior_rejections`.

Third pilot, same 60 scenarios (seed 1; stories, behaviours and the new fields differ from v2 because the
sampler changed), one candidate, no critic. Gates: validator PASS; slang markers at most 5% of dialogues
each (limit 25%); mean speech 89.1 s (limit 85-100); rejection rate 16.7% (target "about 15%": marginal).

| marker (share of dialogues) | v1 | v2_n1 | v2_n3 | v3_n1 |
|---|---|---|---|---|
| ahorita | 30% | 58% | 60% | 5% |
| pues | 65% | 78% | 82% | 3% |
| pe | 17% | 17% | 15% | 2% |
| nomás | 20% | 47% | 52% | 5% |
| este (filler) | 85% | 73% | 70% | 0% |
| o sea | 30% | 39% | 37% | 3% |
| ya pues | 32% | 51% | 50% | 0% |

Other v3_n1 numbers: invented -azo/-ote words 0%, number-rule violations 0% (v2_n1: 5% and 19%), tokens per
accepted dialogue 2,663, 0.96 s wall per dialogue at concurrency 4. Costs of the design: distinct first turns fell
to 27% (they now come from a fixed pool of 14 callee openings and 3 caller templates), "Aló" is in 43% of first
turns, distinct fillers per dialogue fell to 2.9 (fillers are deliberately restricted), and the model still
produces corrupted text (control characters, digits in place of accents) in a share of calls, which the checks
reject. The critic was not run on v3 (it was shown to be saturated).

## Full corpus (`corpus_v1/`): status and statistics

`corpus_v1/dialogues.jsonl` was generated in 9 resumable, gated passes (`tools/run_checkpoints.py`, see
`RUN_CORPUS.md`) between 2026-11-26 and 2026-11-27 and **frozen on 2026-11-28** at 3,977 dialogues (107.5 h estimated
speech, sha256 `8b2df963...94a7d`, 102.4 % of the 105 h target). The last pass (pass 9) ended on HTTP 429 quota errors
with a 28.9 % failed-call rate in that pass (overall 18.0 % of calls), which is why `corpus_v1/STATUS.json` says
`stopped`; since the target was already exceeded, generation was not resumed. The corpus itself validates with 0 errors
(3,977 valid records, no duplicate ids, no story or cell straddling splits; `corpus_v1/validation_report.json`).
Label shares are 40.1 % fraud / 30.0 % legit / 29.9 % legit_hard; the planned 6,300-dialogue ceiling of the driver was
not needed. Nothing inside the marked block below is hand-written: it is rewritten by `tools/stats.py --update-docs`
from `results/stats_v1/stats.json`. Two small differences between totals that look alike: the **words** column
(967,490) is the sum of `word_count`, i.e. whitespace-separated words of all turns (`corpus/checks.py: count_words`),
and it is what the speech-hours estimate uses; the lexical-diversity **tokens** column (966,488) counts accent-folded
lower-case alphanumeric tokens (`corpus/checks.py: normalise_tokens`, regex `[a-z0-9ñ]+`) used for vocabulary and the
baselines. They differ by 1,002 (0.10 %): 1,628 whitespace-separated words are punctuation only (almost all a
standalone em dash) and give no token, while words with internal punctuation (`example.com`, `Wi-Fi`, spelled-out
letters) split into 626 extra tokens.

<!-- corpus-stats:begin -->
**Snapshot of 3,977 dialogues computed on 2026-11-27 UTC from `corpus_v1/dialogues.jsonl`.** The corpus was still being generated; these figures are regenerated, not hand-edited, with `python tools/stats.py --corpus corpus_v1/dialogues.jsonl --out results/stats_v1 --update-docs --figures`. Full tables (CSV), distributions, distinctive terms, generation cost and figures are in `results/stats_v1/`.

| class | dialogues | share | turns | words | est. speech (h) | mean words | mean turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| fraud | 1,594 | 40.1% | 24,933 | 432,820 | 48.1 | 272 | 15.6 |
| legit | 1,194 | 30.0% | 18,057 | 250,867 | 27.9 | 210 | 15.1 |
| legit_hard | 1,189 | 29.9% | 17,540 | 283,803 | 31.5 | 239 | 14.8 |
| **all** | **3,977** | 100.0% | 60,530 | 967,490 | **107.5** | 243 | 15.2 |

Estimated speech = `word_count` x 60 / 150 words per minute (`SPEECH_RATE_WPM` in `corpus/checks.py`, mirrored in `taxonomy.yaml`); pauses, overlaps and ring time are not counted, so real calls would be longer. The 105 h target is `TARGET_HOURS` in `tools/run_checkpoints.py`.

Estimated speech: 107.5 h of the 105 h target (102.4%); target reached.

Dialogues per fraud family (`domain`; legit and legit_hard calls are written around the same 15 topics):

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

Lexical diversity (accent-folded word tokens, both speakers; MATTR is the length-robust type-token ratio; distinct-2 and the similarity are computed on fixed-size samples so they do not drift with corpus size alone):

| scope | tokens | types | TTR | MATTR-500 | distinct-2 (sample) | mean pairwise similarity |
|---|---:|---:|---:|---:|---:|---:|
| all | 966,488 | 13,084 | 0.0135 | 0.522 | 0.352 | 0.025 |
| fraud | 432,616 | 8,079 | 0.0187 | 0.505 | 0.293 | 0.034 |
| legit | 250,384 | 8,148 | 0.0325 | 0.524 | 0.376 | 0.024 |
| legit_hard | 283,488 | 6,939 | 0.0245 | 0.518 | 0.315 | 0.033 |

Near-duplicates (word 2-gram Jaccard >= 0.50, validator definition): 0 dialogue(s) involved (0.00%); pairs within a split 0, across splits 0.

Generation cost (from `usage.jsonl`): 4,848 API calls, 10,716,130 tokens (7,907,012 prompt, 2,809,118 output), 2,694 tokens per accepted dialogue; 18.0% of calls did not yield an accepted text (rejections by reason: number_rule 201, coinage 192, word_budget 123, disclaimer 67, secret_request_in_legit 21, stage_directions 18). Indicative cost about $9.39 at $0.30 / $2.50 per million input / output tokens (price basis copied from `RUN_CORPUS.md`, not re-verified).
<!-- corpus-stats:end -->

Regenerate everything on the current file with one command (a partially written last line is ignored; the validator
part takes a few minutes on thousands of dialogues, add `--fast` to skip it while iterating):

```
python tools/stats.py --corpus corpus_v1/dialogues.jsonl --out results/stats_v1 --update-docs --figures
```

Outputs in `results/stats_v1/`: `stats.json`, `STATS.md`, CSV tables (`groups.csv` per class / fraud family / story / axis,
`lengths_summary.csv`, `length_histograms.csv`, `lexical_diversity.csv`, `distinctive_terms.csv`, `slang_markers.csv`,
`generation_cost.csv`, `cumulative_hours.csv`, `totals.csv`) and `figures/` (PNG 300 dpi and SVG, Spanish labels, Okabe-Ito
colours; `python tools/make_corpus_figures.py` re-draws them from `stats.json`). The schema has no `channel` or `persona`
field, so those are not reported (the closest axes are caller gender, victim age band, region, formality and victim
behaviour). The corpus is frozen; the command below is kept only for reference, and running it would append to
`corpus_v1/` and change the hash, so statistics and baselines would have to be regenerated:

```
python tools/run_checkpoints.py --out-dir corpus_v1 --seed 100 --final 6300 --step 500     --env-file path/to/.env --concurrency 6
```

Seeds 100 (corpus), 9000 (annotation source), 1 and 2 (pilots) never collide in ids (`vsh-s<seed>-...`). The
annotation items come from seed 9000 and are not part of the corpus.

## Round 4: confirmation pilot (prompt p9, `pilot_v4_n1`)

Same 60 scenarios (seed 1), one candidate, no critic. Changes since p8: identity-check rule, widened rule lexicon, a
bigger pool of opening turns (18 callee openings incl. name-based ones, 2 caller templates per register), more light
regional flavour (probability of allowed markers 0.25 neutral / 0.6 informal; the monitor still flags above 25%) and
letters-only link slugs. The slug change removed the main cause of `digits_in_text` rejections: the model copied
links such as `example.com/lzoy6g` with digits.

| metric | v3_n1 (p8) | v4_n1 (p9) |
|---|---|---|
| accepted | 60 | 60 |
| rejection rate (calls) | 16.7% | 9.1% |
| mean speech | 89.1 s | 87.3 s |
| max share of any slang marker | 5% | 8.3% (o sea) |
| distinct first turns / dialogues | 27% | 45% |
| first turn contains "Aló" | 43% | 30% |
| genuine dialogues with secret / full-DNI request | 1 | 0 |
| rule signal: no cue / exact / within one caller turn | 10% / 60% / 80% | 0% / 60% / 100% |
| rule fires on legit+legit_hard | n/a | 7 of 40 (17.5%) |
| tokens per accepted dialogue | 2,663 | 2,516 |

## Annotation kit

`annotation/sample_100.csv` is a blind sample for two raters (see `annotation/INSTRUCTIONS.md`): dialogue
text only, random order, no label columns. `annotation/sample_100_key.csv` holds the true labels and must not
be shared with the raters. After both raters fill their copy:

```
python annotation/agreement.py --rater1 r1.csv --rater2 r2.csv --key annotation/sample_100_key.csv
```

A 300-item, two-annotator study (stratified by class and fraud family, kappa with bootstrap confidence intervals, label-noise
estimate, conventional reading of kappa) is proposed in `annotation/PROTOCOL.md`; `tools/make_annotation_sample.py --stratify
class_family` draws the sample deterministically and `annotation/agreement_ci.py` analyses the filled files.

## Known limitations

The shortcut and leakage findings of the final baseline run (ceiling effect, callee-only shortcut, number-word cue, shared
fictional names, noise model) are summarised in `DATASHEET.md`, section "Known limitations and shortcut probes".

- Text is synthetic, produced by LLM prompts; it is cleaner and more linear than real calls and has
  no ASR noise, overlapping speech or real prosody.
- Single generator model (`gemini-3.5-flash-lite`); style and failure modes of that model are baked in. The
  critic is the same model family (self-preference bias, see above).
- No human validation yet: labels, both signal-turn fields, regional dialect flavour and the critic scores
  have not been checked by people. The annotation kit is ready but unfilled.
- 8 stories per (label, domain): story diversity is still low and dev/test cover 2 stories per cell.
- Entity screening is a name list plus heuristics; spelled-out brand names are not caught. The legit_hard
  rules (no request for secrets, official channel) are checked heuristically only.
- Style is partly enforced by deterministic post-processing (marker removal, turn merging, fixed openings): the
  text is model output edited by rules, and the closed pool of openings lowers opening diversity.
- Rejection rate of the generator is 17-20% of calls (mostly corrupted outputs and rule violations), which sets
  the token cost.
- The recordings and acoustic features of the 27 evaluation calls are not published (they contain the voices of
  real people); `call_evaluation/` holds only aggregated tables, figure data and the script that produced them.

## Licence

- Data (dialogues, annotations, taxonomy, schema, annotation kit, result tables and figures): CC BY 4.0, see
  `LICENSE-DATA`.
- Source code (generator, baselines, tools, tests, scripts): MIT, see `LICENSE`.
