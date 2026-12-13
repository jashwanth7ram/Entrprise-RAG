# Two ways to answer from the DewPoint handbook

**The new verifier is the default.** It prevented an unsupported hotel rate for Pune, but declined three questions the original graph answered. In this run, it used 13.4% more tokens and cost 25.2% more. It still inferred a backup location the handbook never specified.

| Step | Original · `evidence_first` | New default · `verified_draft` |
| --- | --- | --- |
| First Groq call | Select supporting quotes | Draft the answer and select quotes |
| Python | Check the quotes and offsets | Check the quotes and offsets and screen for unsupported names |
| Second Groq call | Answer from the selected text | Judge each claim in the draft against the verified quotes |
| Release | Return the generated answer | Release the exact draft only after a complete positive verdict |

A normal supported question uses two Groq calls and one query embedding. Missing or invalid evidence can end either path early. Follow-ups can add a rewrite call. The benchmark used standalone questions.

## Answer quality

Google's free daily quota ran out after case 8. The first three rows compare only the **same eight cases** on both sides. No paid judge was used. The other seven answerable questions have no new answer scores. These results do not establish a quality difference on the entire handbook.

| Metric | Original | New default | Questions |
| --- | ---: | ---: | ---: |
| RAGAS faithfulness | 1.000 | 0.750 | 8 |
| RAGAS answer correctness | 0.967 | 0.804 | 8 |
| RAGAS answer relevancy | 0.860 | 0.674 | 8 |
| RAGAS context recall | 1.000 | 1.000 | 15 |
| RAGAS context precision | 0.922 | 0.922 | 15 |
| At least one expected quotation in the top three | 15/15 | 15/15 | 15 |
| All expected quotations in the top three | 14/15 | 14/15 | 15 |
| Answered with the expected pages cited | 15/15 | 12/15 | 15 |
| Correct refusals with no citations | 2/2 | 2/2 | 2 |
| PDF highlights verified through the local API | 16/16 | 13/13 | All emitted citations |

Both graphs retrieved identical chunk text, pages and ranks for all 17 questions. Retrieval stayed constant. RAGAS used Gemini 3.5 Flash Lite and reused saved verdicts only for identical metric inputs and judge settings. The original run matched the earlier saved answers on all eight paired cases. The new run matched the original answer on case 5. Each reused score is marked in the metrics JSON.

## Langfuse performance

| Measure across 17 questions | Original | New default |
| --- | ---: | ---: |
| Median graph latency | 1.796 s | 2.245 s |
| Mean graph latency including retries | 5.312 s | 9.067 s |
| Mean time for the final graph attempt | 1.657 s | 5.180 s |
| Median time for the final graph attempt | 1.794 s | 2.243 s |
| Recorded Groq generations including retries | 33 | 31 |
| Query embeddings including retries | 18 | 18 |
| Recorded tokens including embeddings | 26,830 | 30,430 |
| Total estimated cost | $0.00511483 | $0.00640598 |
| Estimated mean cost per question | $0.000301 | $0.000377 |
| Estimated cost of final attempts only | $0.00492571 | $0.00640579 |

The measured interval starts at graph invocation and ends after the result returns. It excludes pacing between cases, HTTP handling, UI animation, and offline judging. Total usage sums generation and embedding spans once. Costs combine the Groq estimates and embedding costs recorded in Langfuse. Use the provider bill for actual charges.

The original had a 64.1-second trace on question 11. The verifier had a 68.427-second trace on question 9. Both included a graph retry. Final-attempt timings exclude the earlier graph attempt and its backoff, but can include provider-side waits. The runs were sequential and small, so network and provider conditions also affect the timings.

## Cases worth reviewing

- **7 · Office days.** The new graph stopped at the quote check despite retrieving the rule for Tuesdays and Thursdays. Gemini marked the refusal unsupported.
- **8 · Home office.** The new answer said “you receive” and omitted the restriction to remote employees. The verifier accepted it. Gemini gave faithfulness zero.
- **12 · Product history.** The claim check rejected the draft even though the retrieved evidence included the drought and the first prototype.
- **14 · Pune.** The original listed both rates and explained the missing classification. The new verifier declined. It avoided assigning a rate, but lost the useful part of the answer.
- **15 · Backup location.** The source specifies primary storage in Mumbai and 35-day backup retention. The verifier incorrectly allowed a claim that the backups themselves were in Mumbai. This is a manual finding. Gemini did not score this new answer.

## Evidence and reproducibility

The local reports `evidence_first.report.md` and `verified_draft.report.md` show each case. Each run's `*.traces.json` file includes its trace IDs. In the project that recorded the run, filter Langfuse by `dewpoint.evidence_first` or `dewpoint.verified_draft`. Numeric RAGAS scores, expected-page checks and correct refusals are attached to the matching traces. Inputs and outputs are masked.

The initial verifier trial exposed the Pune error and led to the stricter checks. Its estimated cost was $0.00525802. The local `history.zip` archive contains that trial and its traces. The comparison excludes this trial. The three 17-question runs together cost approximately $0.01678 for chat and retrieval, excluding separate checks and evaluation. See [the evaluation guide](README.md) for the commands and how to resume scoring.
