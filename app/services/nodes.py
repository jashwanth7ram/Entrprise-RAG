from typing import Literal

from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredWordDocumentLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.runtime import Runtime
from pymupdf import FileDataError

from app.core.config import EMBEDDING_DIMENSIONS, settings
from app.services.state import (
    DOCX_CONTENT_TYPE,
    PDF_CONTENT_TYPE,
    EmbeddingOptions,
    ProcessingState,
    Section,
    TextChunk,
)

EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
EMBEDDING_BATCH_SIZE = 32


def check_extracted_text(state: ProcessingState) -> dict[str, str]:
    if state.get("extraction_status") == "pdf_read_error":
        return {}
    for section in state["sections"]:
        if section["text"]:
            return {"extraction_status": "has_text"}
    return {"extraction_status": "no_extractable_text"}


def extract_pages(state: ProcessingState) -> dict[str, list[Section] | str]:
    sections: list[Section] = []

    try:
        loader = PyMuPDFLoader(state["path"], mode="page")
        for document in loader.lazy_load():
            sections.append({
                "number": document.metadata["page"] + 1,
                "text": document.page_content.strip(),
            })
    except FileDataError:
        return {"sections": [], "extraction_status": "pdf_read_error"}

    return {"sections": sections}


def extract_docx(state: ProcessingState) -> dict[str, list[Section]]:
    loader = UnstructuredWordDocumentLoader(state["path"], mode="elements")
    sections: list[Section] = []

    for element_number, document in enumerate(loader.load(), start=1):
        text = document.page_content.strip()
        if text:
            sections.append({"number": element_number, "text": text})

    return {"sections": sections}


def route_document(state: ProcessingState) -> Literal["extract_pages", "extract_docx"]:
    content_type = state.get("content_type")
    if content_type == PDF_CONTENT_TYPE:
        return "extract_pages"
    if content_type == DOCX_CONTENT_TYPE:
        return "extract_docx"
    raise ValueError(f"Missing or unsupported content_type: {content_type!r}")


def build_chunks(state: ProcessingState) -> dict[str, list[TextChunk]]:
    size = settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
    )

    chunks: list[TextChunk] = []
    for section in state["sections"]:
        for chunk_number, part in enumerate(splitter.split_text(section["text"]), start=1):
            chunks.append({
                "section_number": section["number"],
                "chunk_number": chunk_number,
                "text": part,
            })

    return {"chunks": chunks}


class EmbeddingConfigurationError(RuntimeError):
    pass


def embedding_model() -> str:
    return EMBEDDING_MODEL if settings.OPENROUTER_PAID_EMBEDDINGS else f"{EMBEDDING_MODEL}:free"


def create_embedder(input_type: Literal["passage", "query"]) -> OpenAIEmbeddings:
    api_key = settings.OPENROUTER_API_KEY
    if not api_key:
        raise EmbeddingConfigurationError("Set OPENROUTER_API_KEY in .env and restart the API.")

    return OpenAIEmbeddings(
        model=embedding_model(),
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        dimensions=EMBEDDING_DIMENSIONS,
        chunk_size=EMBEDDING_BATCH_SIZE,
        timeout=30.0,
        check_embedding_ctx_length=False,
        model_kwargs={
            "encoding_format": "float",
            "extra_body": {"input_type": input_type},
        },
    )


def build_embeddings(
    state: ProcessingState, runtime: Runtime[EmbeddingOptions]
) -> dict[str, list[list[float]]]:
    if not (runtime.context and runtime.context.get("embed")):
        return {}

    texts = [chunk["text"] for chunk in state["chunks"]]
    if not texts:
        return {"embeddings": []}

    vectors = create_embedder("passage").embed_documents(texts)

    if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIMENSIONS for v in vectors):
        raise RuntimeError("OpenRouter returned an unexpected number or size of embeddings.")

    return {"embeddings": vectors}
