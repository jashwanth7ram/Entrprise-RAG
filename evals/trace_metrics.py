"""Download the Langfuse timing and usage for one traced DewPoint run."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
from uuid import NAMESPACE_URL, uuid5

from app.core.observability import start_tracing
from evals.report import check_evidence, validate_report
from evals.run_evaluation import save_progress


def usage(spans):
    calls = [s for s in spans if s.type in {"GENERATION", "EMBEDDING"}]
    if not any(s.type == "EMBEDDING" for s in calls) or not any(s.type == "GENERATION" for s in calls):
        raise ValueError("Missing embedding or generation span")
    if any("total" not in (s.usage_details or {}) or "total" not in (s.cost_details or {}) for s in calls):
        raise ValueError("Incomplete token or cost data")
    return {
        "generations": sum(s.type == "GENERATION" for s in calls),
        "embeddings": sum(s.type == "EMBEDDING" for s in calls),
        "tokens": sum(s.usage_details["total"] for s in calls),
        "cost_usd": round(sum(s.cost_details["total"] for s in calls), 12),
    }


def measure(row, spans):
    root, = [s for s in spans if s.name == "dewpoint." + row["trace_run"]]
    # The outer span includes graph retries and backoff. LangGraph is the successful attempt.
    graph = max((s for s in spans if s.name == "LangGraph"), key=lambda s: s.start_time)
    if not root.latency or not graph.latency:
        raise ValueError("Missing graph latency")
    final = [s for s in spans if s.start_time >= graph.start_time and s.start_time <= graph.end_time]
    return {
        "trace_id": row["trace_id"],
        "latency_s": root.latency,
        **usage(spans),
        "final_attempt": {"latency_s": graph.latency, **usage(final)},
    }


def publish_scores(client, rows, report):
    """Attach only numeric scores to the matching masked traces, with stable IDs for retries."""
    validate_report(rows, report)
    for row, case in zip(rows, report["cases"], strict=True):
        tid = row["trace_id"]
        scores = {"ragas." + k: v for k, v in case["scores"].items() if v is not None}
        evidence = check_evidence(row)
        if row["expected_abstention"]:
            scores["folio.correct_refusal"] = int(evidence["declined"])
        else:
            scores["folio.expected_pages_cited"] = int(evidence["correct_page"])
        for name, value in scores.items():
            client.create_score(
                trace_id=tid, score_id=str(uuid5(NAMESPACE_URL, f"folio/{tid}/{name}")),
                name=name, value=value, data_type="NUMERIC",
            )
    client.flush()


def download(path, *, publish=False):
    rows = json.loads(path.read_text())
    output = path.with_suffix(".traces.json")
    saved = json.loads(output.read_text()) if output.exists() else []
    recorded = {s["trace_id"]: s for s in saved}
    tracing = start_tracing()
    if not tracing:
        raise SystemExit("Configure Langfuse first.")
    client = tracing[0]
    results = []
    for number, row in enumerate(rows, 1):
        tid = row["trace_id"]
        if tid not in recorded:
            pages = client.iter_observation_pages(
                trace_id=tid, fields="core,basic,time,usage,metrics", max_items=100
            )
            spans = [span for page in pages for span in page.data]
            try:
                recorded[tid] = measure(row, spans)
            except ValueError as exc:
                raise SystemExit(f"Case {number} is incomplete. Retry after indexing. {exc}") from None
            save_progress(list(recorded.values()), output)
        results.append(recorded[tid])
    save_progress(results, output)
    if publish:
        publish_scores(client, rows, json.loads(path.with_suffix(".metrics.json").read_text()))
    for label, samples in [("Full", results), ("Successful attempt", [r["final_attempt"] for r in results])]:
        latency = [s["latency_s"] for s in samples]
        print(f"{label} ({len(samples)}) mean {mean(latency):.3f}s, median {median(latency):.3f}s, "
              f"{sum(s['tokens'] for s in samples)} tokens, ${sum(s['cost_usd'] for s in samples):.8f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--publish-scores", action="store_true", help="Attach numeric scores to the saved traces.")
    args = parser.parse_args()
    download(args.answers, publish=args.publish_scores)
