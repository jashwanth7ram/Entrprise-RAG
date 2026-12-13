from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from typing import Annotated
from urllib.parse import quote
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, HTTPException, Query, UploadFile
from fastapi.responses import Response
from openai import APIError, APITimeoutError, PermissionDeniedError, RateLimitError
from pydantic import StringConstraints
from pymupdf import FileDataError
from sqlalchemy import delete, distinct, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.db.models import Document, DocumentChunk
from app.db.session import engine
from app.core.observability import graph_config, record_counts
from app.services.nodes import EmbeddingConfigurationError
from app.services.pdf_citations import citation_pdf
from app.services.pdf_graph import pdf_graph
from app.services.state import DOCX_CONTENT_TYPE, PDF_CONTENT_TYPE, ProcessingState

router = APIRouter()
MAX_FILE_SIZE = 10 * 1024 * 1024
PDFChunkReference = Annotated[
    str, StringConstraints(pattern=r"^[1-9][0-9]{0,8}(:[0-9]{1,8}:[0-9]{1,8})?$")
]


@router.get("/documents/{document_id}/pdf/pages/{page_number}")
def open_pdf_citation(
    document_id: UUID,
    page_number: int,
    chunks: Annotated[list[PDFChunkReference], Query(min_length=1, max_length=16)],
):
    references = [tuple(map(int, reference.split(":"))) for reference in chunks]
    with Session(engine) as session:
        document = session.get(Document, document_id)
        if document is None or document.content_type != PDF_CONTENT_TYPE:
            raise HTTPException(status_code=404, detail="PDF not found.")
        filename = document.filename
        path = Path(document.storage_path).resolve()
        if not path.is_relative_to(Path("uploads").resolve()) or not path.is_file():
            raise HTTPException(status_code=404, detail="The original PDF is unavailable.")
        texts = dict(session.execute(
            select(DocumentChunk.chunk_number, DocumentChunk.text).where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.source_type == "page",
                DocumentChunk.source_number == page_number,
                DocumentChunk.chunk_number.in_([reference[0] for reference in references]),
            )
        ).all())

    passages = []
    for number, *region in references:
        text = texts.get(number)
        if text is None:
            raise HTTPException(status_code=404, detail="Cited passage not found.")
        start, end = region if region else (0, len(text))
        if not 0 <= start < end <= len(text):
            raise HTTPException(status_code=422, detail="Invalid citation range.")
        passages.append((text, start, end))

    try:
        content = citation_pdf(path, page_number, passages)
    except (FileDataError, ValueError, IndexError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Folio couldn't open the cited PDF page.") from exc
    return Response(content, media_type="application/pdf", headers={
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename, safe='')}",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    })


@router.get("/documents")
def list_documents():
    is_searchable = select(DocumentChunk.id).where(
        DocumentChunk.document_id == Document.id,
        DocumentChunk.embedding.is_not(None),
    ).exists()
    with Session(engine) as session:
        rows = session.execute(
            select(Document.id, Document.filename, Document.storage_path, is_searchable)
            .order_by(Document.created_at.desc(), Document.id)
        ).all()
    return [
        {
            "document_id": document_id,
            "filename": filename,
            "searchable": searchable,
            "needs_upload": not searchable and not Path(storage_path).is_file(),
        }
        for document_id, filename, storage_path, searchable in rows
    ]


def validate_document_type(file: UploadFile) -> str:
    extension = Path(file.filename or "").suffix.lower()

    try:
        if extension == ".pdf" and file.file.read(5) == b"%PDF-":
            return PDF_CONTENT_TYPE

        if extension == ".docx":
            with ZipFile(file.file) as archive:
                required_files = {"[Content_Types].xml", "word/document.xml"}
                if required_files.issubset(archive.namelist()):
                    return DOCX_CONTENT_TYPE
    except BadZipFile:
        pass
    finally:
        file.file.seek(0)

    raise HTTPException(status_code=415, detail="Upload a PDF or DOCX file.")


@router.post("/documents")
def upload_document(file: UploadFile, embed: bool = False):
    #check file is empty or invalid
    if file.size == 0:
        raise HTTPException(status_code=400, detail="The file is empty.")

    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="The file exceeds 10 MiB.")

    detected_content_type = validate_document_type(file)

    #genereate checksum
    checksum = sha256()
    while True:
        chunk = file.file.read(64*1024)
        if not chunk:
            break
        checksum.update(chunk)
    # upload the file
    checksum_value = checksum.hexdigest()
    document_id = uuid4()
    upload_directory = Path("uploads")
    upload_directory.mkdir(exist_ok=True)
    storage_path = upload_directory / str(document_id)
    file.file.seek(0)
    destination = storage_path.open("xb")

    try:
        with destination:
            copyfileobj(file.file, destination)

        graph_input: ProcessingState = {
            "path": str(storage_path),
            "content_type": detected_content_type,
        }
        statement = (
            insert(Document)
            .values(
                id=document_id,
                filename=(file.filename or "upload")[:255],
                content_type=detected_content_type,
                file_size=storage_path.stat().st_size,
                checksum=checksum_value,
                storage_path=str(storage_path),
            )
            .on_conflict_do_nothing(index_elements=[Document.checksum])
            .returning(Document.id)
        )
        with Session(engine) as session:
            saved_id = session.scalar(statement)
            existing = None
            if saved_id is None:
                if embed:
                    existing = session.scalar(
                        select(Document).where(Document.checksum == checksum_value).with_for_update()
                    )
                if existing is None:
                    raise HTTPException(status_code=409, detail="This file has already been uploaded.")

                has_embeddings = session.scalar(
                    select(DocumentChunk.id)
                    .where(DocumentChunk.document_id == existing.id, DocumentChunk.embedding.is_not(None))
                    .limit(1)
                ) is not None
                if has_embeddings:
                    record_counts(reused=1, file_bytes=file.size)
                    reused = {
                        "filename": existing.filename,
                        "filesize": existing.file_size,
                        "checksum": existing.checksum,
                        "document_id": str(existing.id),
                    }
                    if existing.content_type == PDF_CONTENT_TYPE:
                        reused["extraction_status"] = "has_text"
                    else:
                        reused["element_count"] = session.scalar(
                            select(func.count(distinct(DocumentChunk.source_number)))
                            .where(DocumentChunk.document_id == existing.id)
                        )
                    storage_path.unlink()
                    return reused
                saved_id = existing.id

            try:
                result = pdf_graph.invoke(
                    graph_input, context={"embed": embed}, config=graph_config("ingest_document")
                )
                record_counts(file_bytes=file.size, chunks=len(result["chunks"]), embedded=int(embed))
            except EmbeddingConfigurationError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except APITimeoutError as exc:
                raise HTTPException(
                    status_code=504, detail="The embedding provider took too long. Try again."
                ) from exc
            except RateLimitError as exc:
                raise HTTPException(
                    status_code=503, detail="The embedding provider is busy. Try again shortly."
                ) from exc
            except APIError as exc:
                if isinstance(exc, PermissionDeniedError):
                    message = exc.body if isinstance(exc.body, str) else exc.message
                    if "blocked by content filter" in message.casefold():
                        raise HTTPException(
                            status_code=422,
                            detail="The embedding provider blocked the document text. "
                            "Upload with embed=false to save the document without embeddings.",
                        ) from exc
                raise HTTPException(
                    status_code=502, detail="The embedding provider could not process the file."
                ) from exc

            if embed and not result["chunks"]:
                raise HTTPException(status_code=422, detail="Folio couldn't find readable text in this file.")

            if existing is not None:
                session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == saved_id))
                if Path(existing.storage_path).is_file():
                    storage_path.unlink()
                else:
                    existing.storage_path = str(storage_path)
            embeddings = result.get("embeddings")
            source_type = "page" if detected_content_type == PDF_CONTENT_TYPE else "element"
            chunk_rows = [
                DocumentChunk(
                    document_id=saved_id,
                    source_type=source_type,
                    source_number=chunk["section_number"],
                    chunk_number=chunk["chunk_number"],
                    text=chunk["text"],
                    embedding=embeddings[index] if embeddings is not None else None,
                )
                for index, chunk in enumerate(result["chunks"])
            ]
            session.add_all(chunk_rows)
            session.commit()
    except Exception:
        storage_path.unlink(missing_ok=True)
        raise

    response = {
        "filename": file.filename,
        "filesize": file.size,
        "checksum": checksum_value,
        "document_id": str(saved_id),
    }
    if detected_content_type == PDF_CONTENT_TYPE:
        response["extraction_status"] = result["extraction_status"]
    else:
        response["element_count"] = len(result["sections"])

    return response
