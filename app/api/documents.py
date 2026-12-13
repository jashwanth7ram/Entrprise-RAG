from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from typing import Annotated
from urllib.parse import quote
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from openai import APIError, APITimeoutError, PermissionDeniedError, RateLimitError
from pydantic import StringConstraints
from pymupdf import FileDataError
from sqlalchemy import delete, distinct, func, select
from sqlalchemy.orm import Session

from app.api.auth import User, limit
from app.core.config import settings
from app.db.models import Account, Conversation, Document, DocumentChunk, PendingRemoval, UploadJob
from app.services import storage
from app.services.extraction import InvalidDocument
from app.services.state import CSV_CONTENT_TYPE, JSON_CONTENT_TYPE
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
    user: User,
    chunks: Annotated[list[PDFChunkReference], Query(min_length=1, max_length=16)],
):
    references = [tuple(map(int, reference.split(":"))) for reference in chunks]
    with Session(engine) as session:
        document = session.get(Document, document_id)
        if not document or document.owner_id != user.id or document.status != "uploaded" or document.content_type != PDF_CONTENT_TYPE:
            raise HTTPException(status_code=404, detail="PDF not found.")
        filename = document.filename
        saved_path = document.storage_path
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
        with storage.original(saved_path) as path:
            content = citation_pdf(path, page_number, passages)
    except (FileDataError, ValueError, IndexError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Folio couldn't open the cited PDF page.") from exc
    return Response(content, media_type="application/pdf", headers={
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename, safe='')}",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    })


@router.get("/documents")
def list_documents(user: User):
    is_searchable = select(DocumentChunk.id).where(
        DocumentChunk.document_id == Document.id,
        DocumentChunk.embedding.is_not(None),
    ).exists()
    with Session(engine) as session:
        rows = session.execute(
            select(Document.id, Document.filename, Document.storage_path, is_searchable, Document.version)
            .where(Document.owner_id == user.id, Document.status == "uploaded")
            .order_by(Document.created_at.desc(), Document.id)
        ).all()
    return [
        {
            "document_id": document_id,
            "filename": filename,
            "searchable": searchable,
            "version": version,
            "needs_upload": not searchable and not storage_path.startswith("s3://") and not Path(storage_path).is_file(),
        }
        for document_id, filename, storage_path, searchable, version in rows
    ]


def validate_document_type(file: UploadFile) -> str:
    extension = Path(file.filename or "").suffix.lower()

    try:
        if extension == ".pdf" and file.file.read(5) == b"%PDF-":
            return PDF_CONTENT_TYPE

        if extension == ".docx":
            with ZipFile(file.file) as archive:
                if sum(m.file_size for m in archive.infolist()) > 50 * 1024 * 1024:
                    raise HTTPException(413, "The unpacked DOCX exceeds 50 MiB.")
                required_files = {"[Content_Types].xml", "word/document.xml"}
                if required_files.issubset(archive.namelist()):
                    return DOCX_CONTENT_TYPE
        if extension in {".csv", ".json"}:
            text = file.file.read().decode("utf-8-sig")
            if "\0" not in text and not text.startswith("%PDF-"):
                if extension == ".csv" and len(text.strip().splitlines()) > 1:
                    return CSV_CONTENT_TYPE
                if extension == ".json" and text.lstrip().startswith(("{", "[")):
                    return JSON_CONTENT_TYPE
    except (BadZipFile, UnicodeDecodeError):
        pass
    finally:
        file.file.seek(0)

    raise HTTPException(status_code=415, detail="Upload a PDF, DOCX, CSV or JSON file.")


def process(graph_input: ProcessingState, embed: bool, size: int):
    try:
        result = pdf_graph.invoke(
            graph_input, context={"embed": embed}, config=graph_config("ingest_document")
        )
        record_counts(file_bytes=size, chunks=len(result["chunks"]), embedded=int(embed))
    except InvalidDocument as exc:
        raise HTTPException(422, str(exc)) from exc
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

    if result.get("extraction_status") == "pdf_read_error":
        raise HTTPException(422, "This PDF cannot be read.")
    if embed and not result["chunks"]:
        raise HTTPException(status_code=422, detail="Folio couldn't find readable text in this file.")

    return result


def owned_document(db, owner_id, document_id):
    document = db.scalar(select(Document).where(
        Document.id == document_id, Document.owner_id == owner_id, Document.status == "uploaded"
    ))
    if not document:
        raise HTTPException(404, "Document not found.")
    return document


def forget_chats(db, owner_id, document_id):
    db.execute(delete(Conversation).where(
        Conversation.owner_id == owner_id, Conversation.documents.contains([str(document_id)])
    ))


def ingest(db, owner_id, path, filename, content_type, embed, replace_id=None):
    # Serialize writes per account so two workers cannot both embed the same upload.
    db.get(Account, owner_id, with_for_update=True)
    checksum = sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    previous = owned_document(db, owner_id, replace_id) if replace_id else None
    document = db.scalar(select(Document).where(
        Document.owner_id == owner_id, Document.checksum == checksum, Document.status == "uploaded"
    ))
    if document and (not embed or (previous and previous != document)):
        raise HTTPException(409, "This file has already been uploaded.")
    if not document:
        used = db.scalar(select(func.sum(Document.file_size)).where(Document.owner_id == owner_id)) or 0
        if used + size > settings.MAX_ACCOUNT_MIB * 1024 * 1024:
            raise HTTPException(413, "Account storage limit reached. Delete a file and try again.")
    ready = document and db.scalar(select(DocumentChunk.id).where(
        DocumentChunk.document_id == document.id, DocumentChunk.embedding.is_not(None)
    ).limit(1))
    if ready:
        record_counts(reused=1, file_bytes=size)
    else:
        result = process({"path": str(path), "content_type": content_type}, embed or bool(previous), size)
        if document:
            db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
        else:
            document = Document(id=uuid4(), filename=filename, owner_id=owner_id,
                                file_size=size, content_type=content_type, checksum=checksum,
                                storage_path=storage.store(path))
            if previous:
                document.series_id = previous.series_id
                document.version = previous.version + 1
                previous.status = "superseded"
                forget_chats(db, owner_id, previous.id)
            db.add(document)
            db.flush()
        vectors = result.get("embeddings")
        db.add_all(DocumentChunk(
            document_id=document.id, source_type="page" if content_type == PDF_CONTENT_TYPE else "element",
            source_number=chunk["section_number"], chunk_number=chunk["chunk_number"],
            text=chunk["text"], embedding=vectors[i] if vectors is not None else None,
        ) for i, chunk in enumerate(result["chunks"]))
    if not document.storage_path.startswith("s3://") and not Path(document.storage_path).is_file():
        document.storage_path = storage.store(path)
    if document.storage_path != str(path):
        db.add(PendingRemoval(path=str(path)))
    response = {"filename": document.filename, "filesize": size, "checksum": checksum,
                "document_id": str(document.id), "version": document.version}
    if content_type == PDF_CONTENT_TYPE:
        response["extraction_status"] = "has_text" if ready else result["extraction_status"]
    else:
        response["element_count"] = db.scalar(select(func.count(distinct(DocumentChunk.source_number)))
                                              .where(DocumentChunk.document_id == document.id))
    return response


def cleanup_files():
    # A failed unlink remains queued, even across a server restart.
    with Session(engine) as db:
        for removal in db.scalars(select(PendingRemoval).limit(50).with_for_update(skip_locked=True)):
            try:
                storage.remove(removal.path)
            except (OSError, ValueError):
                continue
            db.delete(removal)
        db.commit()


@router.post("/documents")
def upload_document(file: UploadFile, user: User, embed: bool = False,
                    background: bool = False, replace_id: UUID | None = None):
    if not file.size:
        raise HTTPException(400, "The file is empty.")
    if file.size > MAX_FILE_SIZE:
        raise HTTPException(413, "The file exceeds 10 MiB.")
    content_type = validate_document_type(file)
    limit(f"uploads:{user.id}", settings.UPLOADS_PER_DAY)
    name = Path(file.filename).name
    if len(name) > 255 or "\0" in name:
        raise HTTPException(422, "Choose a shorter filename.")
    path = Path("uploads") / str(uuid4())
    path.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        with Session(engine) as db:
            if replace_id:
                owned_document(db, user.id, replace_id)
            with path.open("xb") as destination:
                copyfileobj(file.file, destination)
            if background:
                job = UploadJob(id=uuid4(), owner_id=user.id, filename=name, path=str(path),
                                replace_id=replace_id)
                db.add(job)
                response = JSONResponse({"job_id": str(job.id)}, status_code=202)
            else:
                response = ingest(db, user.id, path, name, content_type, embed, replace_id)
            db.commit()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if not background:
        cleanup_files()
    return response


@router.get("/jobs/{job_id}")
def job_status(job_id: UUID, user: User):
    with Session(engine) as db:
        job = db.get(UploadJob, job_id)
        if not job or job.owner_id != user.id:
            raise HTTPException(404, "Upload not found.")
        return {"status": job.status, "result": job.result}


@router.get("/documents/{document_id}/versions")
def versions(document_id: UUID, user: User):
    with Session(engine) as db:
        current = owned_document(db, user.id, document_id)
        return [dict(row) for row in db.execute(select(
            Document.id, Document.version, Document.filename, Document.created_at, Document.status
        ).where(Document.owner_id == user.id, Document.series_id == current.series_id)
            .order_by(Document.version.desc())).mappings()]


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: UUID, user: User):
    with Session(engine) as db:
        db.get(Account, user.id, with_for_update=True)
        current = owned_document(db, user.id, document_id)
        for doc in db.scalars(select(Document).where(
            Document.owner_id == user.id, Document.series_id == current.series_id
        )).all():
            forget_chats(db, user.id, doc.id)
            db.execute(delete(UploadJob).where(UploadJob.owner_id == user.id,
                                              UploadJob.result["document_id"].astext == str(doc.id)))
            db.add(PendingRemoval(path=doc.storage_path))
            db.delete(doc)
        db.commit()
    cleanup_files()
