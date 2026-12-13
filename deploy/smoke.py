"""Private release rehearsal with synthetic data and no model requests."""

import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import settings
from app.db.session import engine
from app.main import app
from app.manage import invite
from app.services.search_graph import rank
from langchain_core.documents import Document
from secrets import token_urlsafe


def run():
    if not settings.POSTGRES_DB.startswith("folio_rehearsal_"):
        raise RuntimeError("Use a temporary rehearsal database")
    settings.LANGFUSE_ENABLED = False
    settings.OPENROUTER_API_KEY = None
    settings.GROQ_API_KEY = None
    settings.S3_BUCKET = ""
    with engine.connect() as db:
        assert db.execute(text("SELECT to_regclass('ix_chunks_cosine')")).scalar()
        assert db.execute(text("SELECT count(*) FROM documents WHERE owner_id IS NULL")).scalar() > 0
    with TestClient(app) as client:
        assert client.get("/api/v1/documents").status_code == 401
        assert client.post("/api/v1/auth/register", json={
            "username": "user_" + token_urlsafe(9), "password": token_urlsafe(24), "invitation": invite(False)
        }).status_code == 201
        assert client.get("/api/v1/documents").json() == []
        with pymupdf.open() as source, pymupdf.open() as pdf:
            source.new_page().insert_text((72, 72), "The blue sensor measures humidity.", fontsize=18)
            page = pdf.new_page()
            page.insert_image(page.rect, pixmap=source[0].get_pixmap())
            response = client.post("/api/v1/documents", files={"file": ("scan.pdf", pdf.tobytes())})
        assert response.status_code == 200 and response.json()["extraction_status"] == "has_text"
        doc = "/api/v1/documents/" + response.json()["document_id"]
        assert client.get(doc + "/pdf/pages/1?chunks=1").status_code == 200
        assert client.delete(doc).status_code == 204
    docs = [Document(page_content=word) for word in ("water", "sensor warranty", "car", "cloud")]
    assert len(rank(docs, "warranty")) == 3
    print("Private login, isolation, OCR, citation, deletion, HNSW and reranking passed.")


if __name__ == "__main__":
    run()
