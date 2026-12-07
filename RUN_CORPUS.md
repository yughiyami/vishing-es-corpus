# Running the full corpus generation (for the author)

> **Status: executed.** This runbook was written before the run; the planned 6,300 / 7,500 dialogue ceiling was not
> needed. Generation stopped after pass 9 with 3,977 dialogues and 107.5 h estimated speech (target 105 h), frozen on
> 2026-11-28 (sha256 `8b2df963...94a7d`; the last pass ended on HTTP 429 quota errors, so `corpus_v1/STATUS.json` says
> `stopped`; 0 validation errors). Re-running the commands below would append to the frozen corpus; use them only for a
> new, separate output directory. The statistics command of section 3 is superseded by
> `python tools/stats.py --corpus corpus_v1/dialogues.jsonl --out results/stats_v1 --update-docs --figures`, and the
> real test count is 594 with `python -m unittest discover -s tests`.

This generates `corpus_v1/dialogues.jsonl` (6,300 dialogues, extended up to 7,500 if the estimated speech is
below 105 hours), then the statistics. Nothing here needs a package install; Python 3.10+ and the standard
library are enough. Run everything from the repository root (`vishing-es-corpus/`).

## 0. Before you start

* The Gemini key must be available to the process without being printed. Either set `GEMINI_API_KEY` in the
  shell, or pass the path of a `.env` file with `--env-file` (the file must contain `GEMINI_API_KEY=...`).
  The scripts never print, log or copy the key.
* `python -m pytest tests -q` should report 392 passed (no network).
* Do not start two runs at once on the same `--out-dir`.

## 1. Generate (resumable, gated every 500 dialogues)

```
python tools/run_checkpoints.py --out-dir corpus_v1 --seed 100 --final 6300 --step 500 \
    --env-file path/to/.env --concurrency 6
```

(`--concurrency 4` is the value measured in the pilots; 6 is faster but untested against your rate limits. If you
see many HTTP 429 lines in `corpus_v1/passes/pass_*.log`, use 4.)

What it does: runs `generator/generate.py` with `--resume` up to 500, 1000, ... 6300 dialogues (prompt p9, one
candidate, hard checks, no critic). After every pass it validates the whole file and appends one line to
`corpus_v1/checkpoint_log.jsonl`. If the total estimated speech is still below 105 h after 6300 dialogues it
extends in steps of 500 up to 7,500. Ids look like `vsh-s100-000123`; the pilot seeds (1, 2) and the annotation
seeds (9000, 9001) never collide with them, and the annotation items are not part of the corpus.

Progress and state files in `corpus_v1/`: `dialogues.jsonl`, `usage.jsonl` (every API call with tokens),
`rejected.jsonl` (unusable generations with reasons), `run_summary.json` (aggregated tokens, wall time, rejections by
reason), `checkpoint_log.jsonl`, `validation_report.json` (latest), `STATUS.json`, `passes/pass_NN.{log,json}`.

## 2. Stop conditions (the driver stops, writes `STATUS.json` and prints the resume command)

| Condition | Meaning | What to do |
|---|---|---|
| validator errors | a record failed the schema, entity, split or leakage rules | open `validation_report.json` (`errors`), fix the cause, resume |
| near-duplicate rate above 2% | too many dialogues share most of their word pairs | look at `near_duplicates.top_pairs`; do not resume blindly |
| a slang marker above 25% of dialogues | style drift (e.g. "pues", "ahorita" creeping back) | check the prompt version and `markers` in the report |
| rejection rate of a pass above 25% | the model is producing corrupted text or breaking rules | wait or lower concurrency; look at `rejected.jsonl` |
| verification violations (any) | a genuine call asked for a secret or a full DNI | should be impossible; report it |
| exit 3 | HTTP 400/401/403/404: bad key, model id or request | fix the key or model, resume |
| exit 4 | 5 consecutive HTTP failures: quota (daily or per-minute) or an outage | wait, then resume |

Resume after any stop or interruption (Ctrl+C, closed laptop, quota): run **the same command again**. Existing ids
are skipped, failed scenarios are retried with fresh API seeds, and the counters in `run_summary.json` keep
accumulating. If the daily quota is the cause, run it again after the quota resets.

## 3. Statistics (after `DONE: ... records`)

```
python tools/validate.py corpus_v1/dialogues.jsonl --json corpus_v1/validation_report_final.json
python tools/stats.py --in corpus_v1/dialogues.jsonl --md corpus_v1/STATS.md --json corpus_v1/stats.json
```

`STATS.md` has the per-split / label / domain / tactic / target / behaviour / plot-device / register tables, the length
and vocabulary figures, marker shares, near-duplicate rates, the model-vs-rule signal-turn agreement with the rule
turn as a fraction of the call, and the naive-Bayes leakage baseline (fraud vs not-fraud and 3-class, per class
precision/recall/F1 on dev and test, top 20 tokens per class). If the baseline is near perfect, the file says the
corpus is too easy.

## 4. Expected size, tokens, time and cost

Measured in `pilot_v4_n1` (prompt p9, 60 dialogues, concurrency 4): 1,888 prompt + 628 output = 2,516 tokens per
accepted dialogue including rejected attempts, 0.91 s of wall time per accepted dialogue, rejection rate 9.1%,
mean estimated speech 87 s (150 words/min).

| Quantity for 6,300 dialogues | Estimate |
|---|---|
| tokens | about 15.9M (11.9M prompt, 4.0M output) |
| wall time at concurrency 4 | about 1.6 h (6 workers: probably about 1.1 h, untested) |
| estimated speech | about 150 h (above the 105 h target, so no extension expected) |
| cost | about $13.5 |

Price basis, read directly from the official page https://ai.google.dev/gemini-api/docs/pricing (section Gemini 3.5
Flash-Lite, Standard tab, paid tier, per 1M tokens): "Input price ... $0.30 (text / image / video / audio)" and "Output
price (including thinking tokens) ... $2.50". The estimate is 11.9 x 0.30 + 4.0 x 2.50. Real numbers will differ
(the rejection rate varied from 9% to 20% between pilots); `run_summary.json` has the actual token totals.

## 5. What to send back when it finishes

* `corpus_v1/STATS.md` and `corpus_v1/stats.json`
* `corpus_v1/run_summary.json`, `corpus_v1/checkpoint_log.jsonl` and `corpus_v1/STATUS.json`
* `corpus_v1/validation_report_final.json`
* the last 30 lines of the console output, and if it stopped early: the `STATUS.json` content and the tail of the last
  `corpus_v1/passes/pass_NN.log` (these logs contain ids and statuses, never the key)
* the real token totals from the Google AI Studio usage page if you want the cost cross-checked
* do not send `dialogues.jsonl` (about 40-50 MB) unless asked; keep it out of any public repository until the licence
  and the human validation are decided.
