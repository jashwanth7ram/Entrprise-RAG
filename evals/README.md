# Run Folio's DewPoint evaluation

Run these commands from the project root. Keep API keys in `.env`. The [golden dataset](dewpoint_golden.json) and [comparison](architecture_comparison.md) are included. Raw answers, traces, generated reports and the original handbook stay local. Live retrieval requires the matching Nimbus Orchard handbook to be uploaded with embeddings. The offline commands require the named run files from your own evaluation.

```bash
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Compare the two LangGraph architectures

The [17-question comparison](architecture_comparison.md) includes the matched RAGAS results, Langfuse timings, and estimated costs. The chatbot defaults to `CHAT_ARCHITECTURE=verified_draft`. Use `CHAT_ARCHITECTURE=evidence_first` to select the original graph. Restart the server after changing this setting.

Rebuild the saved reports without model calls.

```bash
python -m evals.report evals/evidence_first.json
python -m evals.report evals/verified_draft.json
```

Google's daily quota interrupted answer scoring after question 8. The new graph's score file is resumable. The following commands are **optional** after the quota resets. They use the configured Google judge and existing OpenRouter similarity embeddings, then update the numeric Langfuse scores. They reuse the saved chat answers and skip completed verdicts.

```bash
python -m evals.ragas_evaluation evals/verified_draft.json --all --reuse evals/evidence_first.json
python -m evals.report evals/verified_draft.json
python -m evals.trace_metrics evals/verified_draft.json --publish-scores
```

Add `--cached-only` to the scoring command to summarize an interrupted run without sending any model requests. Missing verdicts stay unscored. `--reuse` checks the saved dataset hash, model names, and each metric's input fields before copying a score. The comparison is a snapshot of the partial run.

For a new **live** comparison, use new filenames and trace labels. These example commands use paid query embeddings for each process. The API server settings stay unchanged.

```bash
CHAT_ARCHITECTURE=evidence_first python -m evals.run_evaluation --paid-embeddings --trace-run baseline2 --output evals/baseline2.json
CHAT_ARCHITECTURE=verified_draft python -m evals.run_evaluation --paid-embeddings --trace-run verifier2 --output evals/verifier2.json
python -m evals.ragas_evaluation evals/baseline2.json --all
python -m evals.ragas_evaluation evals/verifier2.json --all --reuse evals/baseline2.json
python -m evals.trace_metrics evals/baseline2.json --publish-scores
python -m evals.trace_metrics evals/verifier2.json --publish-scores
```

The trace utility saves timings and costs in `*.traces.json` beside each answer file. Omit `--publish-scores` for a read-only Langfuse download. If indexing is incomplete, repeat the download. The utility keeps completed traces and uses stable score IDs.

## Earlier DewPoint grounding experiment

```bash
python -m evals.report
python -m evals.report evals/grounded.json
```

These commands rebuild `results_groq.report.md` and `grounded.report.md` without calling the database or any models. Read `grounded.json` alongside `grounded.metrics.json` to compare answers and verdicts. See [the tracing guide](../OBSERVABILITY.md) to inspect a live request.

| Check | Baseline | Verified evidence |
| --- | ---: | ---: |
| Faithfulness | 0.800 | 1.000 |
| Answer correctness | 0.856 | 0.917 |
| Answer relevancy | 0.881 | 0.785 |
| Context recall | 1.000 | 1.000 |
| Context precision | 0.922 | 0.922 |
| Expected pages cited | 15/15 | 15/15 |
| Valid highlight offsets | 17/18 | 16/16 |
| Correct refusals | 2/2 | 2/2 |

The same 17 questions returned the same top three chunks in the same order. Groq now selects quotes first. The graph checks each quote against its chunk and passes the matching original text to the answer model. In the Pune example, the answer gives both hotel rates and explains that the handbook does not classify Pune. The top three chunks contained every expected quote on 14 of 15 answerable questions. The missing quote was about the Pune sales office.

Short answers can lose context. For example, “within 2 hours” is supported, but it omits the lost device and the reporting procedure. Gemini inferred generic questions from that answer. This helps explain why relevancy fell even as more claims were grounded.

The comparison uses the same handbook for development and evaluation. The scores describe this sample. The local `history.zip` archive contains intermediate runs and earlier replays. The evaluation scripts do not need the archive. For the final run, the six questions affected by the lookup prompt were regenerated from their verified passages. The other answers stayed unchanged. Each `reused_for_identical_inputs` entry identifies the earlier run supplying a score with identical metric inputs and model settings. The two no-evidence cases are checked separately.

## Repeat the four-question investigation

```bash
python -m evals.ragas_evaluation --cases 6 8 14 15 --output evals/four_cases.json
```

Each entry under `cases` has a question, scores, and details. Read `details.faithfulness[0].statements` for the claims and `details.faithfulness[1].statements` for each verdict and reason. A verdict of 1 means the judge found support. RAGAS averages these verdicts for the answer. A question with no scorable claims has no numeric score.

## Score the same saved answers

For faithfulness alone, use Gemini with `GOOGLE_API_KEY` or `GEMINI_API_KEY`.

```bash
python -m evals.ragas_evaluation
```

For all five metrics, add `--all`. Gemini evaluates the answers, references, and passages. Answer relevancy and correctness also use the paid NVIDIA embedding model through `OPENROUTER_API_KEY`. These commands reuse existing answers and leave the chat server unchanged.

```bash
python -m evals.ragas_evaluation --all
python -m evals.report
```

The runner saves each completed score. Repeat a command after interruption to resume. A completed run reuses its saved scores. To ask Gemini again without replacing the earlier report, choose a new path.

```bash
python -m evals.ragas_evaluation --all --output evals/second_run.json
```

Use `--fresh` only when you intend to replace the selected score file. Judgements can differ between runs. Never point the output at a golden dataset or an answer file.

## Run fresh retrieval and generate new answers

This optional step uses PostgreSQL, the indexed Nimbus Orchard handbook, `GROQ_API_KEY`, and `OPENROUTER_API_KEY`. The examples write to new files. The paid flag selects the paid NVIDIA route for this evaluation process only. Omit it to use the configured route, which defaults to free.

```bash
docker compose up -d postgres
python -m evals.run_evaluation --paid-embeddings --output evals/new_answers.json
python -m evals.ragas_evaluation evals/new_answers.json --all
python -m evals.report evals/new_answers.json
```

The chat graph receives only the question and document ID. The reference answer and expected evidence stay outside the chat prompt.

## Understand the scores

| Metric | What the evaluator checks |
| --- | --- |
| Faithfulness | Which claims in the answer are supported by the retrieved text? |
| Context precision | Do useful passages rank early? A useful first passage followed by two irrelevant passages can earn 1.0. |
| Context recall | How many statements in the reference answer can be supported by the retrieved text? |
| Answer relevancy | RAGAS generates three questions from the answer and compares their embeddings with the original question. |
| Answer correctness | RAGAS combines factual agreement with the reference (75%) and semantic similarity (25%). |

RAGAS scores are averaged over scorable answers. The two questions with no expected evidence are checked separately for Folio's refusal message and an empty citation list. The report also checks quote positions, pages, document IDs, and text offsets. Page matches alone cannot prove that an answer is correct.
