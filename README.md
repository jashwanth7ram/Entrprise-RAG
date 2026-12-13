# Folio

Ask questions about a PDF, DOCX, CSV or JSON file and check the passages behind an answer. Select a PDF citation to open the highlighted page next to the chat.

Folio uses invite-only accounts, private document libraries and server-side chat history. The [EC2 guide](deploy/README.md) covers the SSH tunnel, account setup, backups and release workflow.

## Run locally

Use Python 3.12, Node.js with npm, Docker Compose and Tesseract with English language data for scans. Run the commands from the repository root.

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
python -m app.manage invite --legacy
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn app.main:app --host 127.0.0.1 --port 8012
```

Keep the invitation private. Use it to create the first account, then issue ordinary invitations with `python -m app.manage invite`. Run the worker in a second terminal from the same project directory.

```bash
.venv/bin/python -m app.worker
```

Open [Folio](http://127.0.0.1:8012/) and use **+** to add a PDF, DOCX, CSV or JSON file up to 10 MiB. Try a document with selectable text. Pages containing images with no selectable text use English OCR. Mixed pages use native text. CSV requires a header and at least two columns. JSON accepts an object or array. The [readiness endpoint](http://127.0.0.1:8012/api/v1/ready) checks the database connection.

## How the answer is built

1. FastAPI validates the upload, queues it for the worker, checks per-account duplicates and stores it under `uploads/`. Replacing a file archives its previous version and clears associated chats. Deleting it removes all versions, chunks and linked chats. Previously created backups expire separately.
2. LangGraph extracts pages or elements, splits the text into overlapping chunks and saves 1,024-dimensional embeddings in PostgreSQL with pgvector.
3. For factual questions, the retriever combines text and vector search using reciprocal rank fusion and locally reranks candidates with FlashRank. It returns up to three passages per selected file. Attach up to four files for comparisons. File numbers follow the attachment order. The model downloads once on first use.
4. With `CHAT_ARCHITECTURE=verified_draft`, Groq drafts an answer and selects quotes. Python checks each quote. A second Groq call checks the claims before release. A follow-up can use an additional call to resolve references.

Set `CHAT_ARCHITECTURE=evidence_first` and restart FastAPI to use the earlier graph. The [benchmark](evals/architecture_comparison.md) documents the trade-offs. The verifier can reject answerable questions or miss an unsupported inference. Review the citations when accuracy matters.

### Document summaries

With the default verifier, **Summarize** and **Key details** read chunks from the selected file in document order. Folio divides a 32-chunk budget between selected files. It samples from beginning to end when the budget is exceeded and labels partial summaries. Groq returns the IDs of the excerpts it used. Folio checks the IDs, takes the original text for each citation, then verifies the claims against those passages. This skips the query embedding and uses up to two Groq calls. Topic-specific questions still use hybrid search.

## Storage and provider access

PostgreSQL uses the Compose volume `postgres_data`. Keep both the database and `uploads/` to preserve searchable text and original files. OpenRouter receives embedding inputs. Groq receives questions, relevant passages and, for follow-ups, recent chat context. Use documents you have permission to process with these providers.

The default limit is 25 uploads and 100 questions per account per day, with 15 questions per minute. All file versions count toward 256 MiB. Adjust limits in the environment. For local development, optional `S3_BUCKET` selects an existing private bucket with instance-role access for new uploads. Leave it empty for local storage and local backups.

Gemini evaluation and Langfuse tracing are optional. See the [evaluation guide](evals/README.md) and [tracing guide](OBSERVABILITY.md). Local credentials, uploaded files and raw evaluation runs are excluded from Git.

## Run the tests

Start the local PostgreSQL service first. The tests create a disposable database and mock model calls.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
