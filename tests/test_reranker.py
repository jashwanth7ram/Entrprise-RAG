from unittest.mock import Mock

from langchain_core.documents import Document
from app.services import search_graph


def test_reranking_runs_after_fusion(monkeypatch):
    reranker = Mock()
    monkeypatch.setattr(search_graph, "reranker", lambda: reranker)
    monkeypatch.setattr(search_graph.settings, "RERANK", True)
    docs = [Document(page_content=str(i)) for i in range(6)]
    reranker.compress_documents.return_value = docs[-3:]
    assert search_graph.rank(docs, "question") == docs[-3:]
    reranker.compress_documents.assert_called_once_with(docs, "question")
