"""Collect Folio's answers with python -m evals.run_evaluation from the project root."""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import groq
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.rate_limiters import InMemoryRateLimiter
from langfuse.langchain import CallbackHandler
from openai import RateLimitError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.chat import get_chat_graph
from app.core.config import settings
from app.core.observability import start_tracing
from app.db.models import Document, DocumentChunk
from app.db.session import engine
from app.services import nodes

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_FILE = EVAL_DIR / "dewpoint_golden.json"
RESULTS_FILE = EVAL_DIR / "results_groq.json"
HANDBOOK_SHA256 = "822532d684a0295f42dfa1711d9e1e6bb35c3362e15a6dad4237ee776e2599be"


def get_handbook_id() -> str:
    # The same handbook can have a different document ID after a fresh upload.
    query = (
        select(Document.id)
        .join(DocumentChunk)
        .where(Document.status == "uploaded", Document.checksum == HANDBOOK_SHA256,
               DocumentChunk.embedding.is_not(None))
        .limit(1)
    )
    with Session(engine) as session:
        document_id = session.scalar(query)
    if document_id is None:
        raise RuntimeError("Upload Nimbus_Orchard_Handbook.pdf with embeddings before running.")
    return str(document_id)


def save_progress(results, output):
    data = json.dumps(results, indent=2, ensure_ascii=False)
    with NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False) as temp:
        temp.write(data + "\n")
    Path(temp.name).replace(output)


def main(output=RESULTS_FILE, *, trace_run=None):
    if output.resolve() == GOLDEN_FILE.resolve():
        raise SystemExit("Choose a different output file to preserve the golden dataset.")
    tracing = start_tracing() if trace_run else None
    if trace_run and not tracing:
        raise SystemExit("Configure Langfuse before running a traced evaluation.")
    try:
        collect(output, trace_run, tracing)
    finally:
        if tracing:
            tracing[0].flush()


def collect(output, trace_run, tracing):
    cases = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("The golden dataset is empty.")
    document_id = get_handbook_id()
    graph = get_chat_graph().with_retry(
        retry_if_exception_type=(groq.RateLimitError, ModelRateLimitError),
        exponential_jitter_params={"initial": 60, "max": 60},
        stop_after_attempt=2,
    )
    limiter = InMemoryRateLimiter(requests_per_second=15 / 60)
    previous = []
    if output.exists():
        saved_rows = json.loads(output.read_text(encoding="utf-8"))
        if trace_run and any(r.get("trace_run") != trace_run for r in saved_rows):
            raise SystemExit("Use a separate output file for each traced run.")
        if trace_run and len(saved_rows) == len(cases):
            raise SystemExit("This run is complete. Choose a new output for another run.")
        if len(saved_rows) < len(cases):
            previous = saved_rows
    results = []

    for number, case in enumerate(cases, start=1):
        question = case["question"]
        row = {
            "user_input": question,
            "document_id": document_id,
            "model": settings.CHAT_MODEL,
            "architecture": settings.CHAT_ARCHITECTURE,
            "embedding_model": nodes.embedding_model(),
            "reference": case["reference"],
            "expected_page": case["page"],
            "expected_quote": case["quote"],
            "expected_abstention": case["page"] is None and case["quote"] is None,
        }
        if number <= len(previous):
            saved = previous[number - 1]
            if all(saved.get(key) == value for key, value in row.items()):
                results.append(saved)
                continue

        print(f"[{number}/{len(cases)}] {question}", flush=True)
        limiter.acquire()
        inputs = {"question": question, "document_id": document_id}
        try:
            if tracing:
                client, _, key = tracing
                config = {"run_name": "hybrid_rag", "callbacks": [CallbackHandler(public_key=key)]}
                with client.start_as_current_observation(
                    name=f"dewpoint.{trace_run}",
                    metadata={"case": number, "architecture": settings.CHAT_ARCHITECTURE},
                ):
                    row.update(trace_run=trace_run, trace_id=client.get_current_trace_id())
                    state = graph.invoke(inputs, config=config)
            else:
                state = graph.invoke(inputs)
        except (RateLimitError, groq.RateLimitError, ModelRateLimitError) as error:
            provider = "OpenRouter" if isinstance(error, RateLimitError) else "Groq"
            limit = "daily quota" if "free-models-per-day" in str(error) else "rate limit"
            raise SystemExit(
                f"{provider} {limit} reached. Saved {len(results)}/{len(cases)} answers. "
                "Run the same command after the limit resets to resume."
            ) from None
        matches = state["matches"]
        results.append({
            **row,
            "response": state["answer"],
            "retrieved_contexts": [chunk.page_content for chunk in matches],
            "retrieved_pages": [chunk.metadata["source_number"] for chunk in matches],
            "retrieved_chunk_numbers": [chunk.metadata["chunk_number"] for chunk in matches],
            "citations": state["citations"],
        })
        save_progress(results, output)

    print(f"Saved {len(results)} results to {output}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_FILE)
    parser.add_argument("--trace-run", help="Label a Langfuse benchmark and save per-question trace IDs.")
    parser.add_argument("--paid-embeddings", action="store_true",
                        help="Use the paid OpenRouter route for the same NVIDIA model in this run.")
    args = parser.parse_args()
    if args.trace_run and args.output == RESULTS_FILE:
        parser.error("Use --output to save a traced run separately from the original answers.")
    if args.paid_embeddings:
        settings.OPENROUTER_PAID_EMBEDDINGS = True
    main(args.output, trace_run=args.trace_run)
