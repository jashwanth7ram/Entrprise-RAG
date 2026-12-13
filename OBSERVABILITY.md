# Follow a Folio request in Langfuse

Install `requirements.txt` in your virtual environment. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` in your local `.env` for the same Langfuse project. Restart FastAPI after changing these settings.

```bash
source .venv/bin/activate
python -m uvicorn app.main:app --host 127.0.0.1 --port 8012
```

OpenRouter embeddings default to the free route. To use credits for one server session, prefix the server command with `OPENROUTER_PAID_EMBEDDINGS=true`. This covers both uploads and chat queries. There is no automatic switch to paid usage when the free quota runs out.

## Inspect a chat

1. Ask a question about an indexed document. In your browser's Network panel, select the `POST /api/v1/chat` request and copy the `X-Trace-Id` response header.
2. Open **Traces** in the configured Langfuse project and find that ID. Export runs in the background, so the trace can take a moment to appear.
3. Expand `folio.chat` and then `hybrid_rag`. The outer span measures the API request. Each nested span measures a step inside it. Adding all the durations together would count some time twice.
4. Check `retrieve` for the query embedding and hybrid search. With the default `CHAT_ARCHITECTURE=verified_draft`, Groq drafts an answer and selects quotes in one call to `draft_answer`. In `verify_quotes`, Python checks the source IDs and text, calculates the highlights and screens for capitalized names copied from the question without evidence. This step makes no model call.
5. In `verify_claims`, the second Groq call checks the proposed answer, including any qualifications, against the verified passages. Missing evidence skips this call. A failed or incomplete verdict returns the refusal message with no citations. A follow-up can include a separate `resolve_follow_up` call.
6. Compare the request's `retrieved_chunks`, `citations`, `abstained`, and `http_status` with the message in Folio. The two-call budget applies to an ordinary supported standalone question. Retries can add usage.

For a whole-document summary with `verified_draft`, expect `load_summary_chunks` → `draft_summary` → `verify_quotes` → `verify_claims`. The first step reads up to 12 chunks in document order without embedding the question. The draft supplies source IDs, which Folio resolves to the original chunks. An empty draft or invalid selection stops before claim verification.

The original `CHAT_ARCHITECTURE=evidence_first` path uses `select_evidence` followed by `generate_answer`. Both variants use the same hybrid retriever for factual questions and the same PDF highlighting. See the [benchmark](evals/architecture_comparison.md) for the observed trade-offs.

For `POST /api/v1/documents`, open `folio.upload`. A new upload shows extraction, chunking, and optional embedding. An already indexed document can return early with `reused=1`. HTTP errors are marked on the outer span. A normal refusal is a successful HTTP response.

## Costs and content

Langfuse receives token usage and provider costs when available. For Groq's `openai/gpt-oss-20b`, [the tracing module](app/core/observability.py) estimates missing costs from [Groq's published rates](https://console.groq.com/docs/model/openai/gpt-oss-20b). Review those rates when pricing changes. Treat trace costs as estimates and check the provider bill for actual charges.

Folio masks trace inputs and outputs, skips spans with exception events or status descriptions, and records operational counts. The model providers still receive the text required for inference. The [offline evaluation files](evals/README.md) also contain the handbook text and model answers. Keep private evaluation data out of version control.

Set `LANGFUSE_ENABLED=false` and restart the server to disable tracing. Missing keys also disable it. The [evaluation commands](evals/README.md) invoke the graph directly. The optional `--trace-run` flag creates separate `dewpoint.*` traces with case numbers. They exclude HTTP handling, UI animation and the separate RAGAS judge.
