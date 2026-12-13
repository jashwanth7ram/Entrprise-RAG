
import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    String,
    Integer,
    UUID,
    DateTime,
    CheckConstraint,
    Index,
    ForeignKey,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.core.config import EMBEDDING_DIMENSIONS


# Base class for all database models
class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    __table_args__ = (
        CheckConstraint("file_size > 0", name="check_file_size_positive"),
        Index("idx_documents_created_at", "created_at"),
    )

    # Primary key
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    # Document metadata
    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    content_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    file_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    # SHA-256 checksum prevents duplicate content
    checksum: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False
    )

    # Internal file storage location
    storage_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    # Document processing status
    status: Mapped[str] = mapped_column(
        String(30),
        default="uploaded",
        nullable=False
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )
class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "source_type",
            "source_number",
            "chunk_number",
            name="uq_document_chunks_position",
        ),
        CheckConstraint(
            "source_type IN ('page', 'element')",
            name="ck_document_chunks_source_type",
        ),
        CheckConstraint(
            "source_number >= 1 AND chunk_number >= 1",
            name="ck_document_chunks_positive_position",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_number: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=True
    )



#
