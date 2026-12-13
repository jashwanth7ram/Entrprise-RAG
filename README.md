# Folio

Ask questions about a PDF or DOCX and check the passages behind an answer. Select a PDF citation to open the highlighted page next to the chat.

Folio is a **single-user, local application**. The API has no sign-in or per-user document permissions. Keep it on a trusted machine. Anyone who can reach the API can access the document collection and use the configured model providers.

## Run locally

Use Python 3.12, Node.js with npm, and Docker Compose. Run the commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Edit `.env` before starting PostgreSQL. Set a local `POSTGRES_PASSWORD`, an `OPENROUTER_API_KEY` for embeddings and a `GROQ_API_KEY` for chat. For an existing database, keep its current credentials. The default embedding route uses the free model. Paid embeddings require an explicit opt-in.

```bash
docker compose up -d --wait postgres
python -m alembic upgrade head
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn app.main:app --host 127.0.0.1 --port 8012
```

Open [Folio](http://127.0.0.1:8012/) and use **+** to add a PDF or DOCX up to 10 MiB. Try a document with selectable text. Scans without a text layer need OCR before upload. The [readiness endpoint](http://127.0.0.1:8012/api/v1/ready) checks the database connection.

## How the answer is built

1. FastAPI validates the upload, checks for duplicates and stores the file under `uploads/`.
2. LangGraph extracts pages or elements, splits the text into overlapping chunks and saves 1,024-dimensional embeddings in PostgreSQL with pgvector.
3. For factual questions, the retriever combines text and vector search using reciprocal rank fusion and returns up to three passages from the chosen document.
4. With `CHAT_ARCHITECTURE=verified_draft`, Groq drafts an answer and selects quotes. Python checks each quote. A second Groq call checks the claims before release. A follow-up can use an additional call to resolve references.

Set `CHAT_ARCHITECTURE=evidence_first` and restart FastAPI to use the earlier graph. The [benchmark](evals/architecture_comparison.md) documents the trade-offs. The verifier can reject answerable questions or miss an unsupported inference. Review the citations when accuracy matters.

### Document summaries

With the default verifier, **Summarize** and **Key details** read chunks from the selected file in document order. For files over 12 chunks, Folio samples 12 positions from the first to the last and labels the summary as partial. Groq returns the IDs of the excerpts it used. Folio checks the IDs, takes the original text for each citation, then verifies the claims against those passages. This skips the query embedding and uses up to two Groq calls. Topic-specific questions still use hybrid search.

## Storage and provider access

PostgreSQL uses the Compose volume `postgres_data`. Keep both the database and `uploads/` to preserve searchable text and original files. OpenRouter receives embedding inputs. Groq receives questions, relevant passages and, for follow-ups, recent chat context. Use documents you have permission to process with these providers.

Gemini evaluation and Langfuse tracing are optional. See the [evaluation guide](evals/README.md) and [tracing guide](OBSERVABILITY.md). Local credentials, uploaded files and raw evaluation runs are excluded from Git.

## Run the tests

Start the local PostgreSQL service first. The tests create a disposable database and mock model calls.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
