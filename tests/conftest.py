import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine
from pydantic import SecretStr
from sqlalchemy import create_engine, delete

from app.api import auth, chat, documents
from app import worker, manage
from app.core.config import EMBEDDING_DIMENSIONS, settings
from app.db.models import Document, DocumentChunk
from app.main import app
from app.services import nodes, search_graph


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIMENSIONS
        vector[0 if "warranty" in text.casefold() else 1] = 1.0
        return vector


@pytest.fixture(scope="session")
def database():
    name = f"folio_test_{uuid4().hex}"
    local_postgres = settings.database_url.set(host="127.0.0.1", database="postgres")
    admin = create_engine(local_postgres, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE {name}")

        url = local_postgres.set(database=name)
        engine = create_engine(url)
        try:
            config = Config(Path(__file__).resolve().parents[1] / "alembic.ini")
            config.set_main_option(
                "sqlalchemy.url", url.render_as_string(hide_password=False).replace("%", "%%")
            )
            command.upgrade(config, "head")
            yield engine
        finally:
            engine.dispose()
            with admin.connect() as connection:
                connection.exec_driver_sql(f"DROP DATABASE {name}")
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def vector_engine(database):
    engine = PGEngine.from_connection_string(database.url)
    try:
        yield engine
    finally:
        asyncio.run(engine.close())


@pytest.fixture
def embeddings():
    return Mock(spec=Embeddings, wraps=TestEmbeddings())


@pytest.fixture
def groq_chat(monkeypatch):
    draft = Mock()
    summary = Mock()
    verify = Mock()
    select = Mock()
    answer = Mock()
    follow_up = Mock()
    model = Mock()

    def structured_output(schema, *, method, strict):
        assert method == "json_schema" and strict
        return {
            search_graph.DraftAnswer: draft,
            search_graph.SummaryDraft: summary,
            search_graph.VerificationResult: verify,
            search_graph.EvidenceSelection: select,
            search_graph.GroundedAnswer: answer,
            search_graph.StandaloneQuestion: follow_up,
        }[schema]

    model.with_structured_output.side_effect = structured_output
    monkeypatch.setattr(search_graph, "ChatGroq", Mock(return_value=model))
    return SimpleNamespace(draft=draft.invoke, summary=summary.invoke, verify=verify.invoke, follow_up=follow_up.invoke,
                           select=select.invoke, answer=answer.invoke)


@pytest.fixture
def client(database, vector_engine, embeddings, groq_chat, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", False)
    monkeypatch.setattr(settings, "CHAT_ARCHITECTURE", "verified_draft")
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", None)
    monkeypatch.setattr(settings, "CHUNK_SIZE", 1000)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 150)
    for module in (auth, worker, manage):
        monkeypatch.setattr(module, "engine", database)
    for key, value in dict(ALLOW_REGISTRATION=True, RERANK=False, OCR_ENABLED=False, S3_BUCKET="",
                           SECURE_COOKIES=False).items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(documents, "engine", database)
    monkeypatch.setattr(chat, "engine", database)
    monkeypatch.setattr(nodes, "create_embedder", lambda input_type: embeddings)
    monkeypatch.setattr(search_graph, "create_embedder", lambda input_type: embeddings)
    monkeypatch.setattr(
        search_graph, "PGEngine", SimpleNamespace(from_connection_string=lambda **_: vector_engine)
    )
    chat.get_chat_graph.cache_clear()
    try:
        with TestClient(app) as test_client:
            response = test_client.post("/api/v1/auth/register", json={
                "username": "tester", "password": "test-password-123"
            })
            assert response.status_code == 201, response.text
            yield test_client
    finally:
        chat.get_chat_graph.cache_clear()
        with database.begin() as connection:
            connection.exec_driver_sql("TRUNCATE accounts, usage_limits, invitations, pending_removals CASCADE")
