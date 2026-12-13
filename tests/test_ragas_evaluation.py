import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pydantic import SecretStr

from app.core.config import settings
from evals import ragas_evaluation, run_evaluation
from evals.report import check_evidence, render
from evals.trace_metrics import measure, publish_scores


def test_gemini_grades_saved_answers_without_groq(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("judge-key"))
    client, factory, faithfulness = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(ragas_evaluation.genai, "Client", client)
    monkeypatch.setattr(ragas_evaluation, "llm_factory", factory)
    monkeypatch.setattr(ragas_evaluation, "Faithfulness", faithfulness)
    metric = faithfulness.return_value
    metric.ascore = AsyncMock(return_value=MagicMock(value=1.0))
    sample = {
        "user_input": "How long is the warranty?",
        "response": "Two years.",
        "retrieved_contexts": ["The warranty lasts two years."],
    }

    rows = [
        dict(sample, model="test", expected_abstention=False),
        dict(sample, model="test", expected_abstention=True),
    ]
    output = tmp_path / "test.json"
    report = ragas_evaluation.evaluate(rows, output=output)

    client.assert_called_once_with(api_key="judge-key", vertexai=False, http_options={"timeout": 45000})
    assert factory.call_args.kwargs["provider"] == "google"
    assert factory.call_args.kwargs["model"] == settings.EVAL_MODEL
    assert faithfulness.call_args.kwargs["llm"].judge is factory.return_value
    metric.ascore.assert_awaited_once_with(**sample)
    assert "1.00 (1 scored)" in capsys.readouterr().out
    assert report == json.loads(output.read_text())
    assert report["cases"][1]["scores"] == {}
    assert report["summary"]["faithfulness"] == {"mean": 1.0, "count": 1}
    ragas_evaluation.evaluate(rows, output=output)
    assert metric.ascore.await_count == 1
    rows[0]["response"] = "Three years"
    with pytest.raises(SystemExit, match="Inputs or models changed"):
        ragas_evaluation.evaluate(rows, output=output)


def test_recording_judge_saves_statements_reasons_and_verdicts():
    judge = ragas_evaluation.RecordingJudge(AsyncMock())
    judge.limiter = AsyncMock()
    result = MagicMock()
    checks = {"statements": [{"statement": "Two years", "reason": "Explicit", "verdict": 1}]}
    result.model_dump.return_value = checks
    judge.judge.agenerate.return_value = result
    assert asyncio.run(judge.agenerate("prompt", str)) is result
    assert judge.details == [checks]


def test_reuse_requires_identical_metric_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("judge-key"))
    monkeypatch.setattr(ragas_evaluation.genai, "Client", MagicMock())
    monkeypatch.setattr(ragas_evaluation, "llm_factory", MagicMock())
    metric = MagicMock()
    metric.ascore = AsyncMock(return_value=MagicMock(value=0.75))
    monkeypatch.setattr(ragas_evaluation, "Faithfulness", MagicMock(return_value=metric))
    row = dict(model="model", user_input="Who?", retrieved_contexts=["Ali"], response="Ali",
               expected_abstention=False)
    path = tmp_path / "earlier.json"
    path.write_text(json.dumps([row]))
    ragas_evaluation.evaluate([row], output=path.with_suffix(".metrics.json"))
    saved = ragas_evaluation.evaluate([dict(row, trace_id="new")], reuse=path)
    assert saved["cases"][0]["reused_for_identical_inputs"] == {"faithfulness": "earlier"}
    assert metric.ascore.await_count == 1
    ragas_evaluation.evaluate([dict(row, response="Sam")], reuse=path)
    assert metric.ascore.await_count == 2
    path.write_text("[]")
    with pytest.raises(SystemExit, match="match the source dataset"):
        ragas_evaluation.evaluate([row], reuse=path)


def test_partial_scores_resume_without_regrading_or_publishing_missing_values(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("judge-key"))
    monkeypatch.setattr(ragas_evaluation.genai, "Client", MagicMock())
    monkeypatch.setattr(ragas_evaluation, "llm_factory", MagicMock())
    monkeypatch.setattr(ragas_evaluation, "InMemoryRateLimiter", MagicMock())
    metric = MagicMock()
    metric.ascore = AsyncMock(side_effect=[MagicMock(value=0.5), RuntimeError("quota"), MagicMock(value=1)])
    monkeypatch.setattr(ragas_evaluation, "Faithfulness", MagicMock(return_value=metric))
    rows = [dict(model="test", user_input=f"Q{i}", response="A", retrieved_contexts=["A"],
                 expected_abstention=False, expected_page=1, expected_quote="A", retrieved_pages=[1],
                 retrieved_chunk_numbers=[1], citations=[], trace_id=str(i)) for i in (1, 2)]
    path = tmp_path / "partial.json"
    with pytest.raises(RuntimeError, match="quota"):
        ragas_evaluation.evaluate(rows, output=path)
    partial = ragas_evaluation.evaluate(rows, output=path, cached_only=True)
    assert metric.ascore.await_count == 2
    assert partial["summary"]["faithfulness"] == {"mean": 0.5, "count": 1}
    assert "Partial scoring" in render(rows, partial)
    client = MagicMock()
    publish_scores(client, rows, partial)
    assert [(c.kwargs["trace_id"], c.kwargs["name"]) for c in client.create_score.call_args_list] == [
        ("1", "ragas.faithfulness"), ("1", "folio.expected_pages_cited"), ("2", "folio.expected_pages_cited")
    ]
    finished = ragas_evaluation.evaluate(rows, output=path)
    assert not finished.get("partial") and metric.ascore.await_count == 3
    assert finished["summary"]["faithfulness"] == {"mean": 0.75, "count": 2}


def test_trace_totals_include_retries_but_do_not_double_count_nested_spans():
    def span(name, kind, start, end, cost=0):
        return SimpleNamespace(name=name, type=kind, start_time=start, end_time=end, latency=end - start,
                               usage_details={"total": 10}, cost_details={"total": cost})

    spans = [
        span("dewpoint.test", "SPAN", 0, 65),
        span("hybrid_rag", "CHAIN", 0, 65),
        span("embed", "EMBEDDING", 0, 1, 0.01),
        span("model", "GENERATION", 1, 2, 0.05),
        span("LangGraph", "CHAIN", 62, 65),
        span("embed", "EMBEDDING", 62, 63, 0.01),
        span("model", "GENERATION", 63, 64, 0.05),
        span("model", "GENERATION", 64, 65, 0.02),
    ]
    row = {"trace_id": "trace", "trace_run": "test"}
    result = measure(row, spans)
    assert result["tokens"] == 50 and result["cost_usd"] == pytest.approx(0.14)
    assert result["latency_s"] == 65
    assert result["final_attempt"] == {
        "generations": 2, "embeddings": 1, "tokens": 30, "cost_usd": 0.08, "latency_s": 3,
    }
    spans[-1].cost_details = {}
    with pytest.raises(ValueError, match="Incomplete"):
        measure(row, spans)


def test_page_match_does_not_imply_every_quote_was_retrieved():
    row = {
        "expected_abstention": False, "document_id": "example",
        "expected_page": [4, 4], "expected_quote": ["Hotel stays", "Pune office"],
        "retrieved_contexts": ["History", "Hotel\nstays"], "retrieved_pages": [1, 4],
        "retrieved_chunk_numbers": [1, 2],
        "citations": [{"document_id": "example", "source_number": 4, "chunk_number": 2,
                       "source_type": "page", "highlight_start": 0, "highlight_end": 300}],
    }
    result = check_evidence(row)
    assert result["ranks"] == [2, None]
    assert result["rr"] == 0.5 and result["correct_page"]
    assert not result["complete"] and not result["cited_all"]
    assert result["valid"] == 1 and result["highlights"] == 0
    row["citations"][0]["document_id"] = "other"
    assert check_evidence(row)["valid"] == 0


def test_refusal_requires_both_abstention_and_no_sources():
    row = {"expected_abstention": True, "response": "I couldn't find enough evidence in the documents.",
           "citations": []}
    assert check_evidence(row)["declined"]
    row["citations"] = [{"source_number": 1}]
    assert not check_evidence(row)["declined"]


def test_temporary_error_does_not_duplicate_judgements(monkeypatch):
    client = AsyncMock()
    answer = MagicMock()
    answer.model_dump.return_value = {"verdict": 0, "reason": "Missing"}
    client.agenerate.side_effect = [RuntimeError("503 UNAVAILABLE"), answer]
    judge = ragas_evaluation.RecordingJudge(client)
    judge.limiter = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    asyncio.run(judge.agenerate("prompt", str))
    assert judge.details == [{"verdict": 0, "reason": "Missing"}]
    assert client.agenerate.await_count == 2


def test_replay_preserves_question_ids_and_resumes_after_error(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("test"))
    monkeypatch.setattr(ragas_evaluation.genai, "Client", MagicMock())
    monkeypatch.setattr(ragas_evaluation, "llm_factory", MagicMock())
    metric = MagicMock()
    metric.ascore = AsyncMock(side_effect=[
        MagicMock(value=0.5), RuntimeError("interruption"), MagicMock(value=1.0)
    ])
    monkeypatch.setattr(ragas_evaluation, "Faithfulness", MagicMock(return_value=metric))
    rows = [
        dict(model="test", user_input=f"question {i}", response="answer", retrieved_contexts=["text"],
             expected_abstention=False)
        for i in range(1, 5)
    ]
    path = tmp_path / "part.json"
    with pytest.raises(RuntimeError, match="interruption"):
        ragas_evaluation.evaluate(rows, output=path, selected=[2, 4])
    report = ragas_evaluation.evaluate(rows, output=path, selected=[2, 4])
    assert [c["case"] for c in report["cases"]] == [2, 4]
    assert [c.kwargs["user_input"] for c in metric.ascore.await_args_list] == [
        "question 2", "question 4", "question 4"
    ]
    assert report["summary"]["faithfulness"]["mean"] == 0.75
    with pytest.raises(ValueError, match="Complete"):
        render(rows, report)


def test_fresh_collection_keeps_reference_out_of_chat(monkeypatch, tmp_path):
    graph = MagicMock()
    graph.invoke.return_value = {"answer": "Answer", "matches": [], "citations": []}
    graph.with_retry.return_value = graph
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([
        {"question": "Question", "reference": "Expected", "page": 1, "quote": "Evidence"}
    ]))
    monkeypatch.setattr(run_evaluation, "GOLDEN_FILE", golden)
    monkeypatch.setattr(run_evaluation, "get_handbook_id", lambda: "abc")
    monkeypatch.setattr(run_evaluation, "get_chat_graph", lambda: graph)
    monkeypatch.setattr(run_evaluation, "InMemoryRateLimiter", MagicMock())
    path = tmp_path / "collected.json"
    run_evaluation.main(path)
    graph.invoke.assert_called_once_with({"question": "Question", "document_id": "abc"})
    assert json.loads(path.read_text())[0]["reference"] == "Expected"
    with pytest.raises(SystemExit, match="golden"):
        run_evaluation.main(golden)


def test_report_flags_conflicting_verdicts_without_altering_scores():
    rows = [dict(user_input="Why?", model="test", response="Drought", reference="Drought",
                 expected_abstention=False, expected_page=1, expected_quote="Drought",
                 retrieved_pages=[1], retrieved_contexts=["Drought"], retrieved_chunk_numbers=[1],
                 citations=[])]
    claim = {"statement": "Drought", "reason": "Example"}
    case = {
        "case": 1, "question": "Why?", "scores": {"answer_correctness": 0.6},
        "details": {"answer_correctness": [{"TP": [claim], "FP": [claim], "FN": []}]},
    }
    report = {
        "dataset_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "cases": [case], "judge": "test", "embeddings": "test",
        "summary": {"answer_correctness": {"mean": 0.6, "count": 1}},
    }
    text = render(rows, report)
    assert "Conflicting verdicts" in text and "0.600" in text
    rows[0]["response"] = "New answer"
    with pytest.raises(ValueError, match="Complete"):
        render(rows, report)
