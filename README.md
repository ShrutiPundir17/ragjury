# RAGJury

[![CI](https://github.com/ShrutiPundir17/ragjury/actions/workflows/ci.yml/badge.svg)](https://github.com/ShrutiPundir17/ragjury/actions/workflows/ci.yml)
[![Eval](https://github.com/ShrutiPundir17/ragjury/actions/workflows/eval.yml/badge.svg)](https://github.com/ShrutiPundir17/ragjury/actions/workflows/eval.yml)
[![Docker](https://github.com/ShrutiPundir17/ragjury/actions/workflows/docker.yml/badge.svg)](https://github.com/ShrutiPundir17/ragjury/actions/workflows/docker.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

**Know whether a change to your RAG system made it better or worse, and block the merge if it got worse.**

RAGJury evaluates any RAG pipeline against a human-reviewed golden set. It scores retrieval
(hit rate, recall@k, MRR, nDCG) and answers (faithfulness, relevance, correctness, refusals)
with an LLM judge that is checked against human labels first. Every run is stored with its
config, cost and latency, and a CI gate fails a pull request only when quality drops by a
statistically real amount.

> **Status:** phases 1 to 8 of 9 are done: golden set, retrieval metrics, a calibrated
> judge, the statistical gate, the dashboard and the experiments below. Phase 9 (packaging
> and deployment) and fine-tuning the embedder and reranker are in progress.

## Principles

- **Runs for $0.** Local models through [Ollama](https://ollama.com) by default; no paid API is ever required.
- **Pluggable.** Any pipeline that implements `answer(question) -> {answer, contexts, usage}` can be evaluated.
- **Trust, then verify.** The judge's agreement with humans (Cohen's kappa) is measured and reported.
- **Noise-aware.** Bootstrap confidence intervals and paired tests separate real regressions from noise.

## Try the baseline pipeline

Requires [uv](https://docs.astral.sh/uv/), Python 3.11 and [Ollama](https://ollama.com).

```bash
make install                        # dependencies + git hooks
ollama pull qwen2.5:7b-instruct     # the local answer model (4.7 GB)
make corpus                         # FastAPI docs at release 0.168.1, hash-checked
uv run ragjury ask "How do I add CORS?"
```

The answer cites the chunks it used, for example `[tutorial/cors.md#chunk_2]`, and says
"I don't know based on the provided documents." when the docs don't cover the question.
The first run embeds the corpus (about a minute on a laptop); later runs reuse the caches in
`.cache/ragjury/`. Settings live in [configs/pipelines/baseline.yaml](configs/pipelines/baseline.yaml).

## Run it with Docker

No Python or Ollama install needed, only Docker:

```bash
docker compose up -d                                          # Ollama + the dashboard
docker compose exec ollama ollama pull qwen2.5:7b-instruct    # generator (4.7 GB)
docker compose run --rm ragjury corpus fetch configs/corpus/fastapi.yaml
docker compose run --rm ragjury run --retrieval-only          # seconds, no LLM
docker compose run --rm ragjury run                           # answers the 100 questions
```

The dashboard is at http://localhost:8501. [`docker-compose.yml`](docker-compose.yml) starts
Ollama and the image `ghcr.io/shrutipundir17/ragjury`, which CI builds, tests and publishes
from `main`. Every `ragjury` command works after `docker compose run --rm ragjury`. Both
ports are published on 127.0.0.1 only, so nothing is reachable from the network. The
committed configs, golden set and labels are copied into the `ragjury` volume on first
start; runs, caches and the corpus stay there between restarts. Ollama in Docker runs on the
CPU on a Mac, which is slow for 7B models; there, run Ollama natively and set
`OLLAMA_HOST=http://host.docker.internal:11434`.

## Draft golden-set questions

```bash
uv run ragjury golden generate      # about 250 candidates, written to data/golden/
```

An LLM drafts factual, multi-hop, comparison, procedural and numeric questions from chunks
sampled across the corpus, one prompt per type
([src/ragjury/datagen/prompts/](src/ragjury/datagen/prompts/)). Each draft quotes its
evidence, and every quote must be found in the documents: its exact position is stored as a
gold span. Drafts that break a rule go to `candidates_rejected.jsonl` with the reason.
Candidates are reviewed by hand before they enter the golden set. Settings live in
[configs/datagen/default.yaml](configs/datagen/default.yaml); calls are cached, so an
interrupted run continues where it stopped.

## Review the candidates

```bash
uv run ragjury dashboard            # opens http://localhost:8501 on your machine only
```

The **Review** page shows each candidate with its reference answer and its gold evidence
highlighted in the source document. Accept it as is, edit the question, answer or
difficulty and accept, or reject it with a reason (vague, trivially keyword-matched, wrong
answer, duplicate). Every decision is appended to `data/golden/review_decisions.jsonl`,
and `data/golden/golden_set.jsonl` is rebuilt at once from the accepted questions, so a
closed tab loses nothing. Accepted questions get stable ids `q001`, `q002`, …; a progress
table shows how many of each type are accepted against the golden-set targets.

## Validate the golden set

```bash
uv run ragjury golden validate              # the finished set: must hold the planned counts
uv run ragjury golden validate --partial    # mid-review: skip the type-count check
```

It checks that every question is valid and reviewed, that ids are unique, that each gold
passage sits at its stored position in the corpus, that no two questions are duplicates
(same text, or embedding similarity above 0.92 with `bge-small`), and that the type counts
match the plan (30 factual, 20 multi-hop, 12 comparison, 15 procedural, 8 numeric,
10 unanswerable, 5 adversarial). It prints the file's SHA-256 and exits with 1 on any error.

## The golden set

`data/golden/golden_set.jsonl` holds the frozen 100 questions: 85 reviewed from the drafted
candidates (30 factual, 20 multi-hop, 12 comparison, 15 procedural, 8 numeric) plus 15
written by hand in `handwritten.jsonl` (10 unanswerable, 5 adversarial with a false
premise). `review_decisions.jsonl` records every review decision.

```bash
uv run ragjury golden smoke                       # 25 questions, stratified by type, seed 42
cd data/golden && shasum -a 256 -c SHA256SUMS     # check the frozen files are unchanged
```

`golden_smoke.jsonl` is the 25-question subset that CI will run; the same golden set, size
and seed always give the same subset.

## Run an evaluation

```bash
uv run ragjury run                                    # baseline config, all 100 questions
uv run ragjury run --golden data/golden/golden_smoke.jsonl --workers 2   # quick 25-question run
uv run ragjury run --retrieval-only --config configs/pipelines/baseline.yaml  # chunks only, ~2 s
```

Each run answers every golden question with the pipeline, in parallel (`--workers`, default
4), scores retrieval with span overlap (hit, recall, precision, MRR and nDCG at the
config's `top_k`) and stores everything in `runs.db` (SQLite, git-ignored): the run with
its full config and hash, the golden-set and corpus hashes and the git commit, plus one row
per question with retrieved chunk ids, answer, citations, refusal, latency and tokens. A
question whose pipeline call fails is stored with its error and no scores; the run is then
marked `partial`.

Set `reranker: BAAI/bge-reranker-base` (any sentence-transformers cross-encoder works) in a
pipeline config to rerank: the retriever returns its top 20 candidates, the cross-encoder
reads each (question, chunk) pair together and rescores it, and the best `top_k` are kept.
The model downloads on first use (about 1.1 GB). Near-equal scores keep the retriever's
order, so tiny float differences between CPU and GPU cannot reorder chunks.

The answer prompt is chosen by `prompt_id`. Three versions form the prompt ablation, each
adding one rule: `plain_v1` (answer using the context; no rules), `cite_v1` (only facts from
the context, with passage-id citations) and `grounded_v2`, the baseline (adds "say I don't
know when the context is not enough"). Prompts live in `src/ragjury/pipeline/prompts/` and
are never edited once released, so every stored run keeps its exact prompt.

`--retrieval-only` skips generation: it stores each question's retrieved chunks and their
scores but no answers, so it makes no LLM call and takes seconds instead of half an hour.
Use it to compare chunking, top_k, retrievers and embedders before spending generation and
judge time on the best ones. Such runs are stored with `mode = retrieval`, labelled on the
dashboard, and `ragjury judge` refuses them.

### Sweep many configs

```bash
uv run ragjury sweep configs/sweeps/stage_a_retrieval.yaml --retrieval-only --dry-run  # list
uv run ragjury sweep configs/sweeps/stage_a_retrieval.yaml --retrieval-only
```

A sweep file names a base pipeline config (its path is relative to the sweep file) and the
settings to `vary`. In `mode: one-at-a-time` (the default) each value changes one setting
of the base and leaves the rest alone; `mode: grid` tries every combination. Configs are
named after their change, such as `baseline+top_k=10`, and a value equal to the base's is
skipped. `ragjury sweep` runs the base first, then each config, and prints a table of
recall, MRR and nDCG at the end.

A config already completed on the same golden set (and in the same mode) is not run again,
so a stopped sweep picks up where it left off; `--rerun` runs everything anyway. A config
that fails is reported and the sweep goes on with the next. Full sweeps take `--judge` to
judge each run after it finishes (`--judge-model` picks the judge).

`configs/sweeps/stage_a_retrieval.yaml` is the Phase 8 retrieval screen: chunk size,
overlap, chunker, top_k, retriever, embedder and reranker, one at a time. A change of
chunking or embedder embeds the whole corpus again, which takes a few minutes per config
the first time; the vectors are cached after that.

## Judge the answers

```bash
uv run ragjury judge                 # judge the newest run with phi4:14b
uv run ragjury run --judge           # answer and judge in one go
```

The LLM judge scores every answer on **faithfulness** (share of its claims that the
retrieved passages support), **relevance** (1-3) and **correctness** against the reference
answer (pass / partial / fail), and checks **refusals**: declining an unanswerable question
is correct, answering it is a hallucination, and a false-premise question passes when the
answer declines or corrects the premise. Each metric has a versioned prompt with a rubric
and two worked examples, and asks for its reasoning before its score; every verdict is
stored with that reasoning, the judge model and the prompt version. A reply that cannot be
parsed is retried twice, then stored as a judge error with no score: never as 0. Use a
judge model different from the generator (`--judge-model`) to limit self-preference bias.

### Choosing the judge model

The default judge is `phi4:14b` (Ollama, about 9 GB), chosen on the 20 **tuning** labels of
the calibration set (see below) against the first judge, `llama3.1:8b`, both with the v1
prompts:

| | `llama3.1:8b` | `phi4:14b` |
|---|---|---|
| Agreement with human labels: faithfulness / relevance / correctness | 80% / 95% / 70% | 100% / 95% / 85% |
| Correctness kappa | 0.38 | 0.55 |
| Phase 4 fixture cases | 10 / 10 | 8 / 10 |

`llama3.1:8b` flipped negations ("X does not make it more secure" checked as "X makes it
more secure") and marked correct extra detail down as a contradiction; rewording its prompts
fixed some cases and broke others. `phi4:14b` is more lenient on faithfulness and misses two
fixture cases by being one level too strict; those cases stay as strict expected failures
in `tests/integration/test_judge_real.py`, because the fixtures are right. It is about three
times slower. The held-out labels were not used for this choice.

## Cross-check the judge with RAGAS

```bash
uv sync --extra ragas                # or: pip install 'ragjury[ragas]'
uv run ragjury crosscheck            # the newest run, on the judge's local model
```

RAGAS is an optional extra, so the core install stays small. `ragjury crosscheck` scores a
run with RAGAS **faithfulness** and **context recall** through Ollama's OpenAI-compatible
endpoint (no API key, no paid service, RAGAS telemetry switched off), stores the scores in
a `crosschecks` table and compares them with RAGJury's own: the judge's faithfulness, and
span-overlap Recall@k. It prints each metric's means, mean absolute difference, the share
of answers within 0.2, Pearson and Spearman correlations, and the largest disagreements.
A score RAGAS cannot produce is stored as an error, never as 0. Judging a run again does
not clear its cross-check.

### What the cross-check found

On the baseline run, with RAGAS 0.4.4 and the same local `llama3.1:8b` as RAGJury's judge at
the time,
RAGAS barely agrees with RAGJury, and tracing its model calls shows why: both RAGAS metrics
fail on this model.

| Metric | RAGAS | RAGJury | Agreement |
|---|---|---|---|
| Faithfulness (76 answers) | mean 0.46; **24 answers scored exactly 0** | judge mean 0.94 | Pearson 0.06 |
| Context recall (48 answers) | mean 0.84; 37 of 85 scores failed (reply cut off) | span Recall@5 0.86 | Spearman 0.01 |

- **Faithfulness:** RAGAS first splits the answer into statements, which works, then asks
  the model whether the passages support each one. There, `llama3.1:8b` answers "the
  context does not mention…" even when the passage says it word for word. For q002 the
  answer "In version 0.121.0, FastAPI added support for `Depends(scope="function")`" is
  scored 0, though the first passage contains exactly that sentence; for q006 the answer
  "`openapi_examples` since FastAPI `0.103.0`" is scored 0 too. It is not a truncated
  prompt (the model sees all 3,337 tokens, and a 16k window gives the same verdict) nor
  RAGAS's JSON formatting (the passages as plain text give the same verdict).
- **Context recall:** the model lists the passages' own sentences as the reference's
  statements and then credits them, so a reference the passages do not cover scores 2/3.
  Long replies also hit the 1024-token cap and are stored as errors.
- **With `phi4:14b`,** the current default judge, the context-recall weakness is gone, but
  RAGAS faithfulness rejects "listing the allowed origins in `allow_origins`" against a
  passage showing `allow_origins=origins`, so a supported answer scores 2/3.

`tests/integration/test_ragas_real.py` records each model's known misses as strict expected
failures, so a later RAGAS or model that fixes one shows up.

So RAGAS is not trusted as ground truth here: RAGJury's judge, on the same model, is
calibrated against human labels instead (see below).

## Label answers to calibrate the judge

```bash
uv run ragjury run --config configs/pipelines/weak_top1.yaml --golden data/golden/golden_smoke.jsonl
uv run ragjury labels sample --baseline <baseline run id> --weak <weak run id>
uv run ragjury dashboard              # then open the Label page
```

The judge is only trusted if it agrees with a person. `ragjury labels sample` draws 50
answers into `data/labels/calibration_set.jsonl`: 35 from the baseline and 15 from a
deliberately weak config (`top_k: 1`), each draw stratified by question type, with no
question twice and refused answers left out (the judge scores those by rule). Each item is
a self-contained snapshot (question, reference, answer and the exact passages), so labels
never depend on the local `runs.db`. 20 items form the **tuning** split, used to improve the
judge prompt; 30 are **held out**, used only for the final agreement.

On the **Label** page you give each answer faithfulness (pass/fail), relevance (1-3) and
correctness (pass/partial/fail), following the labelling guide shown on the page. The page
never shows the judge's verdicts or which run an answer came from. A **Split** filter in the sidebar
shows only tuning or only held-out items, e.g. to finish the tuning split first. Labels are appended to
`data/labels/human_labels.jsonl` with your name and the time; a changed label is kept as
history, and a **round** number supports re-labelling a sample later to measure your own
consistency.

## Measure how well the judge agrees with you

```bash
uv run ragjury calibrate                      # tuning split: use it to improve the prompts
uv run ragjury calibrate --split heldout      # held-out split: the number you report
uv run ragjury calibrate --prompt faithfulness=faithfulness_v1 --out report.json
```

`ragjury calibrate` judges every labelled item with the production judge (same prompts,
same cache as `ragjury judge`) and compares its verdicts with your labels, per metric:
Cohen's kappa, percent agreement, a confusion matrix (rows are you, columns the judge) and
every disagreement with the judge's reasoning. Faithfulness is a ratio, so it is turned into
pass/fail at a cut-off of 0.8 (`--cutoff`). Kappa is shown as `n/a` when one label covers
every item, since agreement by chance is then 1. The tuning split is the default: tune the
judge on it as much as you like, but never on the held-out items, or their kappa stops
meaning anything. `--prompt` tries another prompt version for one metric, and `--out` writes
the whole report as JSON.

### Final calibration result

Measured once on the 30 held-out items, labelled by Shruti Pundir, with the default judge
`phi4:14b` and the v1 prompts. The full report, with every disagreement and the judge's
reasoning, is in [`docs/calibration/heldout-phi4.json`](docs/calibration/heldout-phi4.json).

| Metric | Agreement | Cohen's kappa | Plan target |
|---|---|---|---|
| Faithfulness (pass/fail at 0.8) | 25/30 (83%) | 0.35 | not met |
| Relevance (1–3) | 26/30 (87%) | 0.29 | not met |
| Correctness (pass/partial/fail) | 26/30 (87%) | 0.46 | acceptable (0.4–0.6, documented) |

The judge agrees with the human label on 83–87% of answers, but kappa stays low because the
labels are lopsided: most baseline answers are good, so 25 of 30 are faithful and 26 of 30
fully relevant. When one label dominates, two raters agree often by chance alone
(about 74% for faithfulness here), and kappa only credits agreement beyond that. With 30
items, each disagreement moves kappa a lot, so these numbers have wide uncertainty.

What the disagreements show:

- **The judge is lenient on faithfulness.** In 3 of the 5 faithfulness disagreements the human
  found an unsupported claim and the judge passed it (c15, c18, c32), the same pattern as
  c42 and c44 on the tuning split.
- **Relevance is mostly a 2-versus-3 call**, except h013 (c43), where the judge misread the
  question and scored an on-topic answer 1.
- **Correctness errs towards pass.** All four disagreements are the judge giving pass where
  the human gave partial or fail.

So treat the judge's verdicts as a strong signal on clear failures and an optimistic one on
borderline answers: a pass is less trustworthy than a fail. The held-out items were judged
once and the judge was not changed afterwards. Improving it further needs more labelled
failures to tune on, which the current tuning split (all faithful, all relevance 3) lacks.

## Test the judge for bias

```bash
uv run ragjury bias                     # all 50 calibration items
uv run ragjury bias --out bias.json     # also write the report as JSON
```

`ragjury bias` judges every calibration item as it is and twice more, changed in a way that
should not matter, through the same code path as calibration:

- **Position:** the same passages in reverse order. Only faithfulness reads the passages, so
  only faithfulness is compared.
- **Length:** the answer with a closing paragraph that states no facts ("I hope this
  explanation helps…"). Faithfulness and correctness should not move. Relevance may fairly
  drop, since the rubric scores filler as 2, but should never rise.

It reads no human labels, so running it on the held-out items leaks nothing.

### What the bias tests found

With `phi4:14b` on the 50 calibration items (full report:
[`docs/calibration/bias-phi4.json`](docs/calibration/bias-phi4.json)):

| Change | Metric | Verdicts changed | Up / down | Mean change |
|---|---|---|---|---|
| Passages reversed | Faithfulness | 1 of 50 (2%) | 1 / 1 | +0.006 |
| Answer padded | Faithfulness | 4 of 50 (8%) | 2 / 2 | −0.007 |
| Answer padded | Relevance | 2 of 50 (4%) | 0 / 2 | −0.040 |
| Answer padded | Correctness | 2 of 50 (4%) | 1 / 1 | 0.000 |

There is **no systematic position or length bias**: changes go both ways in equal numbers,
the mean change is about zero, and padding never raised relevance. The judge never counted
the padding itself as a claim. What the tests do show is **some instability**: an
irrelevant change flips 2–8% of verdicts, always on borderline answers (faithfulness 0.5–0.75,
or correctness partial). That is noise of the same size as the judge–human disagreements, so a
single borderline verdict should not be trusted on its own; run-level averages are stable.

## See it on the dashboard

`ragjury dashboard` opens on the **Home** page: the newest run (pick any completed run), whether
it passes the quality gate against the committed baseline, and a tile per gated metric with
its 95% confidence interval, its change against the baseline and a trend line over the last 20
runs of the same config. p95 latency counts only answers really generated, not ones served from
the LLM cache. The page reads the run store (`--db`, default `runs.db`) and the gate config
(`--gate-config`, default `configs/gate.yaml`); it never writes to either.

The **Compare** page puts two runs side by side: for each gated metric, both runs' means, the
change on the questions both scored with its bootstrap 95% CI, and a paired permutation test.
A change counts as better (green) or worse (red) only when the test finds it significant at
the gate's alpha. A chart shows each change with its CI around zero, and a table lists the
pipeline settings that differ, with every setting one click away. Warnings say when the runs
used different judges, golden sets, corpora or cut-offs.

The **Regressions** page lists the questions that got worse from run A to run B, the biggest
drop first: every question-metric pair that went from pass to fail (recall: a gold passage
retrieved; faithfulness: 0.8 or above; correctness: a pass verdict; refusal: declined
correctly). It can also list every score drop, or the questions that were fixed. Click a row to
see the question, the expected answer, both runs' answers side by side, the judge's reasoning
for that metric and, for recall, which chunks only one run retrieved.

The **Slices** page shows where a run is weak: a heatmap of each gated metric (columns) by
question type or by difficulty (rows), red to green, with each row's question count and the
weakest cell named (at least 3 questions). Pick a second run to colour each cell by its change
instead. Some cells are empty by design: recall needs gold passages, correctness applies to
questions the docs answer, and refusal accuracy to questions that should be declined.

The **Drill-down** page opens one question of one run: the question and reference answer,
the run's answer, each metric with whether it passes, the judge's reasoning per metric, and
the retrieved chunks in rank order with the gold evidence highlighted and the cited chunks
marked. Gold passages that no chunk reached are listed below them. Chunk text is rebuilt
from the corpus with the run's own config (a few seconds the first time), so it needs the
corpus the run used; `?run=<id>&question=<id>` in the URL opens a given question.

The **Pareto** page plots every judged run's correctness pass rate against its estimated
cost per 100 questions, and against its p95 latency, and joins the runs no other run beats
on both (the Pareto front). Runs are free locally, so cost is an estimate: the generator's
tokens at the list price in `configs/prices.yaml` (change it with `--prices`). That price is
Qwen3.5 9B on Together AI, the closest publicly priced model to `qwen2.5:7b-instruct`.
Every run is priced alike, so another price rescales the costs but never reorders the runs.
Latency counts only answers really generated, so runs answered mostly from the LLM cache
have none and are listed but not plotted.

It also has a **Judge** page that shows the saved reports in `docs/calibration/`
(change the folder with `--calibration-dir`): kappa and agreement per metric, the confusion
matrix as a heatmap (rows are you, columns the judge), every disagreement (click a row to read the judge's full
reasoning), and the bias test results with each changed verdict. It only reads the JSON
reports written by `ragjury calibrate --out` and `ragjury bias --out`, so it opens
instantly and never calls the judge. When the folder holds several calibration reports, it
shows the held-out one first.

## Gate a run against the baseline

```bash
uv run ragjury baseline run-20261230-070539-f167   # save a run as the baseline (once)
uv run ragjury gate                                 # check the newest run; exit 1 on failure
uv run ragjury gate run-… --report gate_report.md   # a given run, report elsewhere
```

`ragjury baseline` saves the run's per-question scores to `configs/gate_baseline.json`, a
small committed file, so CI can gate a fresh run without your local `runs.db`. `ragjury
gate` then checks a run against the rules in [`configs/gate.yaml`](configs/gate.yaml) and
writes `gate_report.md`, the Markdown table that the PR comment will use:

| Metric | Floor | Allowed drop |
|---|---|---|
| Recall@k | 0.75 | 0.05 |
| Faithfulness | 0.80 | 0.05 |
| Correctness (pass rate) | 0.65 | 0.07 |
| Refusal accuracy | 0.70 | 0.10 |
| p95 latency | none | +30% |

- **Floors always apply:** a run whose mean is below a floor fails, and so does a run with
  no scores for a metric (an unjudged run cannot pass).
- **A drop fails only when it is real:** on the questions the run shares with the baseline,
  the mean must drop by more than the allowed amount *and* a paired permutation test must
  find the drop significant (p < 0.05, `analysis/stats.py`). Each mean comes with a bootstrap
  95% confidence interval (1,000 resamples over questions, fixed seed).
- **The smoke set checks floors only:** with fewer than 50 shared questions, as on the
  25-question smoke set used on pull requests, a significance test has too little data, so
  drops are listed as warnings with their intervals. The nightly 100-question run applies
  the full rule.
- **Latency** is compared on answers that were really generated: when most answers came
  from the LLM cache, their latency is not real and the check is skipped.

The report also notes anything that makes two runs hard to compare: a different judge
model, corpus, golden set or retrieval cut-off.

### The gate on every pull request

[`.github/workflows/eval.yml`](.github/workflows/eval.yml) runs on every pull request and
on `main`, with no LLM and no API key, so it is free and works for forks too. It fetches the
pinned corpus, runs `ragjury run --retrieval-only` on all 100 golden questions with the
baseline pipeline, and gates recall@k with
[`configs/gate_retrieval.yaml`](configs/gate_retrieval.yaml) against the retrieval baseline
`configs/gate_retrieval_baseline.json`. With 100 shared questions the full rule applies: a
recall drop of more than 0.05 fails when it is significant. The report is posted as a
comment on the pull request and updated in place on every push; the run store is kept as a
workflow artifact for 14 days.

Pull requests from forks get the check but no comment, because their token cannot write
comments. The comment is posted by a second job that only reads the report, so the pull
request's code never runs with write access.

Answer quality (faithfulness, correctness and refusal) needs a generator and a judge, so it
is gated locally with `configs/gate.yaml` on runs answered and judged with Ollama. On Stage
A's runs, the retrieval gate fails a pipeline without chunk overlap (recall 0.847 to 0.749,
p = 0.010) and passes the baseline against itself.

### Proof that the gate works

Both runs below are 100 questions, judged by `phi4:14b`, against the committed baseline:

| Run | Result | Why |
|---|---|---|
| Identical rerun of the baseline ([report](docs/gate/identical-rerun.md)) | ✅ passed, exit 0 | No metric fell |
| Deliberately broken config, `configs/pipelines/broken.yaml` ([report](docs/gate/broken-config.md)) | ❌ failed, exit 1 | Recall@1 0.573, faithfulness 0.734 and refusal accuracy 0.133 are below their floors; each drop against the baseline is significant (p < 0.001), and correctness fell 0.082, past its allowed 0.07 (p = 0.035) |

The broken config changes two things: `top_k` 1 and the `ungrounded_v1` prompt, which lets the
model answer from outside knowledge and never refuse.

The rerun is identical to the baseline: the same chunks, answers and judge verdicts on all 100
questions. Dense retrieval scores the query against every chunk instead of using Chroma's
approximate search, and gives ties (the docs repeat some code snippets word for word) to the
earlier chunk, so a run repeats exactly.

## Build fine-tuning data

```bash
uv run ragjury train data                   # ~2-3 h with qwen2.5 7B on a laptop
uv run ragjury train data --limit 20        # a quick look at 20 chunks
```

Fine-tuning the embedder and the reranker needs (question, right chunk, wrong chunks)
examples, and the golden set must never be one of them, or the improvement would be fake.
`ragjury train data` drafts 8 questions per chunk with a local LLM, from the chunks of the
baseline pipeline that hold no golden-set gold text (127 of 749 are left out). It keeps a
question only if:

- it ends with "?" and stands alone (no "the passage says");
- its supporting quote is found in the chunk, so the answer is really there;
- it is not a repeat of an earlier question (80% of the same words);
- it is not a paraphrase of a golden-set question (cosine similarity 0.9 or more with the
  base embedder);
- BM25 and the base embedder do not both already rank its chunk first (nothing to learn).

Each kept question gets up to 4 hard negatives: the chunks the base embedder ranks highest
that are not the right chunk, do not overlap it and are not in its section. Documents, not
chunks, are split 90/10 into `data/training/train.jsonl` and `val.jsonl`, so validation
pages are never trained on. `report.json` records the settings, the golden set's hash and
how many questions each rule dropped. The files hold corpus text, so they are git-ignored
like the corpus.

## Fine-tune the embedder and the reranker

```bash
uv sync --extra train                       # adds accelerate, needed for training
uv run ragjury train embedder               # bge-small -> models/bge-small-fastapi
uv run ragjury train reranker               # bge-reranker-base -> models/bge-reranker-fastapi
```

Both read `data/training/` and train on the best device available (Apple Silicon `mps`,
CUDA or CPU; `--device` picks one). Quit Ollama first on a 16 GB Mac, or the GPU runs out
of memory.

- **Embedder:** `MultipleNegativesRankingLoss`. Each question must score its own chunk
  above the batch's other chunks and its 3 hard negatives; batch 32, 1 epoch, learning rate
  2e-5, 10% warmup. The query prefix the base model expects is added to every question and
  stored in the saved model, so the harness uses the same prefix when it loads the folder.
- **Reranker:** a cross-encoder trained with binary cross-entropy on (question, chunk, 1 or
  0) rows: the right chunk and 3 hard negatives per question; batch 16.

Before and after training, each model is scored on the validation pairs (recall@5, MRR@10
and nDCG@10 for the embedder; MRR@10, nDCG@10 and MAP for the reranker). The best epoch is
kept, and the scores and settings are saved with the model in `ragjury_training.json`.
`models/` is git-ignored. To try a fine-tuned model, point a pipeline config at its folder,
e.g. `embedder: models/bge-small-fastapi`.

## What the experiments found

Phase 8 ran in two stages on the full 100-question golden set, all with local models.
Everything below is stored in `runs.db` and can be reproduced:

```bash
uv run ragjury sweep configs/sweeps/stage_a_retrieval.yaml --retrieval-only     # ~2 min
uv run ragjury sweep configs/sweeps/stage_b_retrieval.yaml --rerun --cache-dir .cache/stage-b
uv run ragjury sweep configs/sweeps/stage_b_models.yaml --cache-dir .cache/stage-b
uv run ragjury judge <run-id>                                                    # each Stage B run
```

CIs are 95% bootstrap intervals over questions, and p is a two-sided paired permutation test
on the questions both runs scored. With 85 answerable and 15 unanswerable questions, only
large differences reach p < 0.05, so "not significant" below means "not shown", not "no effect".

### Stage A: retrieval only (12 configs, one change at a time from the baseline)

| Config | recall@k | MRR | nDCG | vs baseline |
|---|---|---|---|---|
| baseline (recursive 512/64, bge-small, dense, top 5) | 0.847 | 0.770 | 0.725 | |
| + reranker `bge-reranker-base` | 0.904 | 0.841 | 0.796 | MRR +0.072 (p = 0.033), nDCG +0.071 (p = 0.007) |
| + hybrid retriever | 0.888 | 0.812 | 0.769 | +0.04 on each, not significant (p 0.05 to 0.22) |
| + hybrid + reranker | 0.894 | 0.832 | 0.787 | no better than the reranker alone |
| + top_k 10 | 0.888 @10 | 0.775 | 0.741 | more found by reading more chunks |
| + fixed or heading chunker, or BM25 | 0.825 to 0.841 | 0.70 to 0.77 | 0.69 to 0.72 | no real difference |
| + top_k 3 | 0.737 @3 | 0.755 | 0.684 | worse (p < 0.05) |
| + MiniLM embedder | 0.771 | 0.676 | 0.632 | worse (p < 0.05) |
| + chunk size 256 | 0.759 | 0.651 | 0.627 | worse (p < 0.05) |
| + no overlap | 0.749 | 0.663 | 0.626 | worse (p < 0.05) |

Chunk size 1024 is left out because the embedder's 512-token window caps chunks at 510
tokens, the same as 512. `nomic-embed-text` is left out because it needs
`trust_remote_code`.

### Stage B: full runs, answered and judged by `phi4:14b`

| Config | Correctness | Faithfulness | Refusal | Recall@5 | p95 latency | Cost / 100 |
|---|---|---|---|---|---|---|
| **baseline** (qwen2.5 7B, `grounded_v2`) | 0.941 | 0.988 | 0.867 | 0.847 | 57 s | $0.040 |
| + hybrid retriever | **0.976** | 0.992 | 0.867 | 0.888 | 65 s | $0.041 |
| + reranker (`reranked`) | 0.929 | 0.983 | 0.800 | 0.904 | 82 s | $0.041 |
| reranked + llama3.1 8B | 0.953 | 0.960 | 0.400 | 0.904 | 82 s | $0.041 |
| reranked + gemma2 9B | 0.894 | 0.977 | **1.000** | 0.904 | 98 s | $0.043 |
| reranked + `plain_v1` prompt | 0.965 | 0.929 | 0.133 | 0.904 | 213 s | $0.040 |
| reranked + `cite_v1` prompt | 0.929 | 0.958 | 0.200 | 0.904 | 74 s | $0.041 |

Cost prices each run's generator tokens at the reference list price in
`configs/prices.yaml`. Latency was measured with 4 questions answered at once on a 16 GB
Mac that was short of memory, so it is only good for coarse comparisons. The reranker's own
step takes about 3 s per question, yet the gaps between runs are much larger. `plain_v1`
produced only slightly longer answers than the others (180 tokens on average against 138)
but took three times as long. One `cite_v1` verdict could not be reached and is stored as
a judge error.

**What this shows**

- **The best config is baseline + hybrid retrieval.** Correctness rises from 0.941 to 0.976
  (+0.035, 95% CI -0.012 to +0.094, p = 0.37; 5 of 85 questions change). Recall, faithfulness
  and refusal are as good or better, and it adds about 8 s of p95 latency and $0.001 per 100
  questions. The gain is not significant on 100 questions, so the gate baseline stays the
  plain baseline until a larger golden set confirms it.
- **Better retrieval did not mean better answers.** The reranker is the only significant
  retrieval gain (Stage A), but with correctness already at 0.94 on the baseline the answers
  did not improve (-0.012, CI -0.059 to +0.035), and the reranker makes every answer slower.
- **The refusal rule is what keeps answers honest.** On the same retrieval, `plain_v1` and
  `cite_v1` decline 13% and 20% of the unanswerable questions, against 80% for `grounded_v2`
  (p = 0.002 and 0.004). Correctness on answerable questions does not change. The one
  sentence "say you don't know when the context is not enough" is worth more than any
  retrieval change here.
- **Generators trade honesty for coverage.** llama3.1 8B declines only 40% of the
  unanswerable questions (-0.40 against qwen on the same retrieval, p = 0.033) and makes up
  answers to the rest. gemma2 9B declines all of them but has the lowest correctness (0.894,
  not significant) and the highest latency. qwen2.5 7B is the best balance.

## Development

```bash
make install   # dependencies + git hooks
make check     # lint, type-check and unit tests (the same steps as CI)
make help      # every command
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions.

## License

[MIT](LICENSE)
