from typing import NotRequired, TypedDict

CSV_CONTENT_TYPE = "text/csv"
JSON_CONTENT_TYPE = "application/json"
PDF_CONTENT_TYPE = "application/pdf"
DOCX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class Section(TypedDict):
    number: int  # PDF page number or DOCX element number
    text: str


class TextChunk(TypedDict):
    section_number: int
    chunk_number: int
    text: str


class ProcessingState(TypedDict):
    path: str
    content_type: str
    sections: NotRequired[list[Section]]
    extraction_status: NotRequired[str]  # Set by the PDF branch.
    chunks: NotRequired[list[TextChunk]]
    embeddings: NotRequired[list[list[float]]]


class EmbeddingOptions(TypedDict):
    embed: bool
