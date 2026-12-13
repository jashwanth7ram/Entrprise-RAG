import json
from hashlib import sha256
from io import BytesIO
from uuid import UUID

import groq
import httpx
import pymupdf
import pytest
from docx import Document as WordDocument
from langchain_core.exceptions import ModelRateLimitError, ModelTimeoutError
from openai import APIConnectionError, APITimeoutError, PermissionDeniedError, RateLimitError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.documents import MAX_FILE_SIZE
from app.core.config import EMBEDDING_DIMENSIONS, settings
from app.db.models import Document, DocumentChunk
from app.services.search_graph import (
    Claim, DraftAnswer, EvidenceQuote, EvidenceSelection, GroundedAnswer, StandaloneQuestion, VerificationResult,
    SUMMARY_LIMIT, SummaryDraft, is_document_summary,
)

DOCUMENTS = "/api/v1/documents"
CHAT = "/api/v1/chat"
WARRANTY = "The DewPoint sensor has a two-year warranty."
POLICY = f"Service policy. {WARRANTY}"
QUESTION = "What is the DewPoint warranty?"
SUMMARY = "Summarize the main points in this document."
EMBEDDING_REQUEST = httpx.Request("POST", "https://example.test/embeddings")
CHAT_REQUEST = httpx.Request("POST", "https://example.test/chat")


def make_pdf(*pages):
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((72, 72), text)
        return pdf.tobytes()


def make_scan():
    with pymupdf.open(stream=make_pdf("Text printed on a scanned page.")) as source:
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_image(page.rect, pixmap=source[0].get_pixmap())
            return pdf.tobytes()


def upload(client, data, *, filename="handbook.pdf", content_type="application/pdf", embed=True):
    return client.post(
        DOCUMENTS, params={"embed": str(embed).lower()}, files={"file": (filename, data, content_type)}
    )


def ask(client, document_id, question, *, history=()):
    return client.post(CHAT, json={
        "document_id": document_id, "question": question, "history": list(history)
    })


@pytest.fixture
def handbook():
    return make_pdf("This handbook covers installation and cleaning.", POLICY)


@pytest.fixture
def handbook_id(client, handbook):
    response = upload(client, handbook)
    assert response.status_code == 200, response.text
    return response.json()["document_id"]


def test_evidence_first_remains_available(client, handbook_id, groq_chat, monkeypatch):
    monkeypatch.setattr(settings, "CHAT_ARCHITECTURE", "evidence_first")
    groq_chat.select.side_effect = [
        EvidenceSelection(evidence=[EvidenceQuote(source_number=1, quote="A fabricated quote")]),
        EvidenceSelection(evidence=[EvidenceQuote(source_number=1, quote=WARRANTY)]),
    ]
    groq_chat.answer.return_value = GroundedAnswer(answer=WARRANTY, limitation="The price is unspecified.")
    response = ask(client, handbook_id, "What is the warranty and price?")
    assert response.status_code == 200
    assert response.json()["answer"] == WARRANTY + "\n\nThe price is unspecified."
    assert groq_chat.select.call_count == 2
    assert "fabricated" not in groq_chat.answer.call_args.args[0][-1][1]
    groq_chat.draft.assert_not_called()
    groq_chat.verify.assert_not_called()


@pytest.mark.parametrize("question", [
    SUMMARY, "What are the most important details in this document?", "Please summarise my CV.",
    "Give me an overview of the attached PDF", "Summarize this résumé", "What is this document about?",
])
def test_whole_document_questions(question):
    assert is_document_summary(question)


@pytest.mark.parametrize("question", [
    "Summarize the warranty policy", "Summarize this document's section on pricing.",
    "Summarize the last answer", QUESTION,
])
def test_specific_questions_keep_hybrid_search(question):
    assert not is_document_summary(question)


def test_summary_reads_selected_document_and_verifies_original_text(client, groq_chat, embeddings):
    pages = ["Alex Harper - Software Developer", "Skills: Python and SQL",
             "Education: Computer Science", "Built a reporting dashboard."]
    doc_id = upload(client, make_pdf(*pages), filename="cv.pdf").json()["document_id"]
    upload(client, make_pdf("Other candidate: Lee"), filename="other.pdf")
    summary = "Alex Harper built a reporting dashboard."
    groq_chat.summary.return_value = SummaryDraft(answer=summary, source_numbers=[1, 4, 4])
    groq_chat.verify.return_value = VerificationResult(
        complete=True, claims=[Claim(statement=summary, supported=True, reason="")],
    )
    response = ask(client, doc_id, SUMMARY, history=[{"question": "Earlier?", "answer": "Unknown"}])
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"] == summary
    assert [c["source_number"] for c in data["citations"]] == [1, 4]
    assert all(c["document_id"] == doc_id for c in data["citations"])
    prompt = groq_chat.summary.call_args.args[0][-1][1]
    for n, page in enumerate(pages, start=1):
        assert f"[{n}]\n{page}" in prompt
    assert "Other candidate" not in prompt
    assert json.loads(groq_chat.verify.call_args.args[0][-1][1])["passages"] == [pages[0], pages[3]]
    citation = data["citations"][1]
    reference = f"{citation['chunk_number']}:{citation['highlight_start']}:{citation['highlight_end']}"
    source = client.get(f"{DOCUMENTS}/{doc_id}/pdf/pages/4", params={"chunks": reference})
    with pymupdf.open(stream=source.content) as pdf:
        assert pdf[3].first_annot is not None
    groq_chat.summary.assert_called_once()
    groq_chat.verify.assert_called_once()
    groq_chat.draft.assert_not_called()
    groq_chat.follow_up.assert_not_called()
    embeddings.aembed_query.assert_not_called()


@pytest.mark.parametrize("ids", [[], [0], [1, 3], [1]])
def test_summary_rejects_bad_ids_or_unsupported_facts(client, handbook_id, groq_chat, ids):
    invented = "The warranty covers flooding."
    groq_chat.summary.return_value = SummaryDraft(answer=invented, source_numbers=ids)
    groq_chat.verify.return_value = VerificationResult(
        complete=True, claims=[Claim(statement=invented, supported=False, reason="No flood coverage stated")],
    )
    data = ask(client, handbook_id, SUMMARY).json()
    assert data["citations"] == []
    assert invented not in data["answer"]
    assert groq_chat.verify.call_count == int(ids == [1])


def test_long_summary_samples_from_start_to_end_and_discloses_coverage(client, groq_chat):
    pages = [f"Project number {i}." for i in range(2 * SUMMARY_LIMIT)]
    doc_id = upload(client, make_pdf(*pages)).json()["document_id"]
    groq_chat.summary.return_value = SummaryDraft(answer=pages[-1], source_numbers=[SUMMARY_LIMIT])
    groq_chat.verify.return_value = VerificationResult(
        complete=True, claims=[Claim(statement=pages[-1], supported=True, reason="")],
    )
    data = ask(client, doc_id, SUMMARY).json()
    prompt = groq_chat.summary.call_args.args[0][-1][1]
    assert prompt.count("Project number") == SUMMARY_LIMIT
    assert pages[0] in prompt and pages[-1] in prompt
    assert "selected passages" in data["answer"]
    assert data["citations"][0]["source_number"] == len(pages)


def test_docx_summary_keeps_element_numbers(client, groq_chat):
    doc = WordDocument()
    doc.add_paragraph("Skills")
    doc.add_paragraph("Python and SQL")
    content = BytesIO()
    doc.save(content)
    doc_id = upload(client, content.getvalue(), filename="cv.docx").json()["document_id"]
    summary = "Skills include Python and SQL."
    groq_chat.summary.return_value = SummaryDraft(answer=summary, source_numbers=[1, 2])
    groq_chat.verify.return_value = VerificationResult(
        complete=True, claims=[Claim(statement=summary, supported=True, reason="")],
    )
    data = ask(client, doc_id, SUMMARY).json()
    assert data["answer"] == summary
    assert [(c["source_type"], c["source_number"]) for c in data["citations"]] == [
        ("element", 1), ("element", 2),
    ]


def test_pdf_upload_chat_and_clickable_citation(client, handbook_id, database, groq_chat):
    other_pdf = make_pdf("The DewPoint warranty is 90 days in this other document.")
    assert upload(client, other_pdf, filename="other.pdf").status_code == 200

    with Session(database) as session:
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == UUID(handbook_id))
            .order_by(DocumentChunk.source_number)
        ).all()
        assert [(row.source_type, row.source_number, row.text) for row in chunks] == [
            ("page", 1, "This handbook covers installation and cleaning."),
            ("page", 2, POLICY),
        ]
        assert all(len(row.embedding) == EMBEDDING_DIMENSIONS for row in chunks)

    groq_chat.draft.return_value = DraftAnswer(
        evidence=[EvidenceQuote(source_number=1, quote=WARRANTY)], answer=WARRANTY, limitation="",
    )
    groq_chat.verify.return_value = VerificationResult(
        complete=True, claims=[Claim(statement=WARRANTY, supported=True, reason="")],
    )
    response = ask(client, handbook_id, QUESTION)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["answer"] == WARRANTY
    assert answer["citations"] == [{
        "document_id": handbook_id,
        "filename": "handbook.pdf",
        "source_type": "page",
        "source_number": 2,
        "chunk_number": 1,
        "highlight_start": POLICY.index(WARRANTY),
        "highlight_end": len(POLICY),
    }]
    groq_chat.draft.assert_called_once()
    groq_chat.verify.assert_called_once()
    groq_chat.follow_up.assert_not_called()
    prompt = groq_chat.draft.call_args.args[0][-1][1]
    assert json.loads(groq_chat.verify.call_args.args[0][-1][1]) == {
        "question": QUESTION, "answer": WARRANTY, "passages": [WARRANTY],
    }
    assert groq_chat.verify.call_args.kwargs["max_tokens"] == min(1536, settings.CHAT_MAX_OUTPUT_TOKENS)
    assert f"[1]\n{POLICY}" in prompt
    assert "90 days" not in prompt

    citation = answer["citations"][0]
    reference = f"{citation['chunk_number']}:{citation['highlight_start']}:{citation['highlight_end']}"
    source = client.get(
        f"{DOCUMENTS}/{handbook_id}/pdf/pages/{citation['source_number']}",
        params={"chunks": reference},
    )
    assert source.status_code == 200, source.text
    assert source.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=source.content) as pdf:
        assert pdf.page_count == 2
        assert list(pdf[0].annots()) == []
        page = pdf[1]
        annotation, = list(page.annots())
        assert annotation.type[1] == "Highlight"
        highlighted = pymupdf.Quad(annotation.vertices).rect
        assert tuple(highlighted) == pytest.approx(tuple(page.search_for(WARRANTY)[0]), abs=0.01)

    groq_chat.follow_up.return_value = StandaloneQuestion(question=QUESTION)
    follow_up = ask(client, handbook_id, "How long does it last?", history=[{
        "question": QUESTION, "answer": answer["answer"]
    }])
    assert follow_up.status_code == 200, follow_up.text
    assert follow_up.json() == answer
    groq_chat.follow_up.assert_called_once()
    assert groq_chat.follow_up.call_args.kwargs["max_tokens"] == 768


@pytest.mark.parametrize("embed_first", [True, False])
def test_duplicate_upload_reuses_the_same_document(client, handbook, database, embeddings, tmp_path, embed_first):
    first = upload(client, handbook, embed=embed_first)
    assert first.status_code == 200, first.text
    reused = upload(client, handbook, filename="same-content.pdf")
    assert reused.status_code == 200, reused.text
    assert reused.json()["document_id"] == first.json()["document_id"]
    assert reused.json()["checksum"] == sha256(handbook).hexdigest()
    embeddings.embed_documents.assert_called_once()

    duplicate = upload(client, handbook, embed=False)
    assert duplicate.status_code == 409, duplicate.text
    assert len(list((tmp_path / "uploads").iterdir())) == 1
    with Session(database) as session:
        assert len(session.scalars(select(Document.id)).all()) == 1
        chunks = session.scalars(select(DocumentChunk)).all()
        assert len(chunks) == 2
        assert all(chunk.embedding is not None for chunk in chunks)


def test_docx_upload_preserves_element_numbers(client, database):
    document = WordDocument()
    document.add_heading("Product coverage", level=1)
    document.add_paragraph(WARRANTY, style="No Spacing")
    data = BytesIO()
    document.save(data)
    response = upload(client, data.getvalue(), filename="coverage.docx", content_type="application/octet-stream")
    assert response.status_code == 200, response.text
    assert response.json()["element_count"] == 2
    with Session(database) as session:
        chunks = session.scalars(select(DocumentChunk).order_by(DocumentChunk.source_number)).all()
        assert [(chunk.source_type, chunk.source_number, chunk.text) for chunk in chunks] == [
            ("element", 1, "Product coverage"), ("element", 2, WARRANTY)
        ]


@pytest.mark.parametrize("filename, data, status", [
    ("empty.pdf", b"", 400),
    ("too-large.pdf", b"x" * (MAX_FILE_SIZE + 1), 413),
    ("mislabelled.pdf", b"plain text", 415),
    ("not-a-zip.docx", b"plain text", 415),
    ("unsupported.csv", b"a,b\n", 415),
    ("truncated.pdf", b"%PDF-1.7\nThis file was truncated.", 422),
], ids=["empty", "too-large", "spoofed-pdf", "bad-docx", "unsupported", "corrupted-pdf"])
def test_rejects_invalid_uploads(client, database, embeddings, tmp_path, filename, data, status):
    response = upload(client, data, filename=filename)
    assert response.status_code == status, response.text
    embeddings.embed_documents.assert_not_called()
    assert list((tmp_path / "uploads").glob("*")) == []
    with Session(database) as session:
        assert session.scalar(select(Document.id)) is None


def test_rejects_image_only_scan_for_chat(client, embeddings, tmp_path):
    response = upload(client, make_scan())
    assert response.status_code == 422, response.text
    assert "readable text" in response.json()["detail"]
    embeddings.embed_documents.assert_not_called()
    assert list((tmp_path / "uploads").glob("*")) == []


@pytest.mark.parametrize("evidence", [
    [], [EvidenceQuote(source_number=99, quote=WARRANTY)],
    [EvidenceQuote(source_number=1, quote="Made up evidence.")],
    [EvidenceQuote(source_number=1, quote=" ")],
], ids=["no-evidence", "invented-source", "invented-quote", "empty-quote"])
def test_returns_no_answer_without_valid_evidence(client, handbook_id, groq_chat, evidence):
    groq_chat.draft.return_value = DraftAnswer(evidence=evidence, answer="An invented PIN.", limitation="")
    response = ask(client, handbook_id, "What is the Bluetooth PIN?")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "answer": "I couldn't find enough evidence in the documents.",
        "citations": [],
    }
    groq_chat.draft.assert_called_once()
    groq_chat.verify.assert_not_called()


def test_chat_requires_groq_key(client, handbook_id, monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    response = ask(client, handbook_id, QUESTION)
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_embedding_limit_is_distinct_from_chat_limit(client, handbook_id, embeddings, groq_chat):
    embeddings.aembed_query.side_effect = RateLimitError(
        "free-models-per-day", response=httpx.Response(429, request=EMBEDDING_REQUEST), body=None
    )
    response = ask(client, handbook_id, QUESTION)
    assert response.status_code == 503
    assert "OpenRouter's daily embedding quota" in response.json()["detail"]
    groq_chat.draft.assert_not_called()
    groq_chat.verify.assert_not_called()


@pytest.mark.parametrize("error, status", [
    (ModelTimeoutError("Timeout"), 504),
    (ModelRateLimitError("Busy"), 503),
    (groq.APITimeoutError(request=CHAT_REQUEST), 504),
    (groq.RateLimitError("Busy", response=httpx.Response(429, request=CHAT_REQUEST), body=None), 503),
])
def test_chat_provider_errors_return_actionable_status(client, handbook_id, groq_chat, error, status):
    groq_chat.draft.side_effect = error
    response = ask(client, handbook_id, QUESTION)
    assert response.status_code == status, response.text
    assert response.json()["detail"]


@pytest.mark.parametrize("error, status", [
    (APITimeoutError(request=EMBEDDING_REQUEST), 504),
    (RateLimitError("Busy", response=httpx.Response(429, request=EMBEDDING_REQUEST), body=None), 503),
    (APIConnectionError(request=EMBEDDING_REQUEST), 502),
], ids=["timeout", "rate-limit", "connection-error"])
def test_embedding_failure_rolls_back_upload_and_allows_retry(
    client, handbook, database, embeddings, tmp_path, error, status
):
    embeddings.embed_documents.side_effect = error
    response = upload(client, handbook)
    assert response.status_code == status, response.text
    assert list((tmp_path / "uploads").glob("*")) == []
    with Session(database) as session:
        assert session.scalar(select(Document.id)) is None
        assert session.scalar(select(DocumentChunk.id)) is None

    embeddings.embed_documents.side_effect = None
    retry = upload(client, handbook)
    assert retry.status_code == 200, retry.text


def test_content_filter_allows_upload_without_embeddings(client, handbook, embeddings):
    embeddings.embed_documents.side_effect = PermissionDeniedError(
        "Blocked by content filter", response=httpx.Response(403, request=EMBEDDING_REQUEST), body=None
    )
    blocked = upload(client, handbook)
    assert blocked.status_code == 422, blocked.text
    assert "embed=false" in blocked.json()["detail"]

    saved = upload(client, handbook, embed=False)
    assert saved.status_code == 200, saved.text
    response = ask(client, saved.json()["document_id"], QUESTION)
    assert response.status_code == 409, response.text
    embeddings.embed_documents.assert_called_once()


@pytest.mark.parametrize("verdict", [
    None, VerificationResult(complete=True, claims=[]),
    VerificationResult(complete=False, claims=[Claim(statement=WARRANTY, supported=True, reason="")]),
    VerificationResult(complete=True, claims=[
        Claim(statement=WARRANTY, supported=True, reason=""),
        Claim(statement="Flooding is covered", supported=False, reason="No evidence of flood coverage"),
    ]),
], ids=["missing", "empty", "incomplete", "unsupported-claim"])
def test_rejects_unverified_answer_even_with_authentic_quote(client, handbook_id, groq_chat, verdict):
    groq_chat.draft.return_value = DraftAnswer(
        evidence=[EvidenceQuote(source_number=1, quote=WARRANTY)], answer=WARRANTY + " Flooding is covered.",
        limitation="",
    )
    groq_chat.verify.return_value = verdict
    response = ask(client, handbook_id, QUESTION)
    assert response.status_code == 200
    assert response.json() == {
        "answer": "I couldn't find enough evidence in the documents.", "citations": []
    }
    groq_chat.draft.assert_called_once()
    groq_chat.verify.assert_called_once()


def test_question_alone_cannot_supply_the_missing_city_classification(client, groq_chat):
    policy = "Hotel stays cost up to 6,000 in major cities and 3,500 elsewhere."
    doc = upload(client, make_pdf(policy)).json()["document_id"]
    question = "What is the hotel limit in Pune?"
    evidence = [EvidenceQuote(source_number=1, quote=policy)]
    groq_chat.draft.return_value = DraftAnswer(
        evidence=evidence, answer="Pune is a major city, so the limit is 6,000.", limitation=""
    )
    response = ask(client, doc, question)
    assert response.json()["citations"] == []
    assert "Pune" not in response.json()["answer"]
    groq_chat.verify.assert_not_called()

    limitation = "The policy does not specify which rate applies to Pune."
    groq_chat.draft.return_value = DraftAnswer(evidence=evidence, answer=policy, limitation=limitation)
    groq_chat.verify.return_value = VerificationResult(complete=True, claims=[
        Claim(statement=policy, supported=True, reason=""),
        Claim(statement=limitation, supported=True, reason=""),
    ])
    response = ask(client, doc, question)
    assert response.json()["answer"] == policy + "\n\n" + limitation
    assert len(response.json()["citations"]) == 1
    assert json.loads(groq_chat.verify.call_args.args[0][-1][1])["answer"] == response.json()["answer"]


def test_matched_quotes_keep_original_offsets_and_merge_overlap():
    from langchain_core.documents import Document as Passage
    from app.services.search_graph import verify_evidence

    text = "Terms. The two-year\n  warranty applies."
    chunks = [Passage(page_content=text, metadata={
        "document_id": "test", "source_type": "page", "source_number": 2, "chunk_number": n,
    }) for n in (1, 2)]
    selected = EvidenceSelection(evidence=[
        EvidenceQuote(source_number=n, quote="The two‑year warranty applies.") for n in (1, 2)
    ])
    citations, quotes = verify_evidence(selected, chunks)
    assert len(citations) == 1
    assert quotes == [text[7:]]
    assert citations[0]["highlight_start"] == 7 and citations[0]["highlight_end"] == len(text)


@pytest.mark.parametrize("quote", ["10 days", "110 day"])
def test_evidence_cannot_split_words_or_numbers(quote):
    from langchain_core.documents import Document as Passage
    from app.services.search_graph import verify_evidence

    selected = EvidenceSelection(evidence=[EvidenceQuote(source_number=1, quote=quote)])
    passage = Passage(page_content="Coverage lasts 110 days.")
    assert verify_evidence(selected, [passage]) == ([], [])


def test_embedding_route_requires_opt_in(monkeypatch):
    from app.services.nodes import EMBEDDING_MODEL, embedding_model

    monkeypatch.setattr(settings, "OPENROUTER_PAID_EMBEDDINGS", False)
    assert embedding_model() == EMBEDDING_MODEL + ":free"
    monkeypatch.setattr(settings, "OPENROUTER_PAID_EMBEDDINGS", True)
    assert embedding_model() == EMBEDDING_MODEL
