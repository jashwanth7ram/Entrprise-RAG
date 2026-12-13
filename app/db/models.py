
import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    func, text,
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
from sqlalchemy.dialects.postgresql import JSONB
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
        UniqueConstraint("series_id", "version", name="uq_document_version"),
        Index("uq_owner_checksum", "owner_id", "checksum", unique=True,
              postgresql_where=text("status = 'uploaded'")),
    )

    # Primary key
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    owner_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("accounts.id"), index=True)
    series_id: Mapped[uuid.UUID] = mapped_column(UUID, default=uuid.uuid4)
    version: Mapped[int] = mapped_column(default=1)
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
        Index("ix_chunks_cosine", "embedding", postgresql_using="hnsw",
              postgresql_ops={"embedding": "vector_cosine_ops"}),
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
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_number: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=True
    )


class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)


class LoginSession(Base):
    __tablename__ = "login_sessions"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"))
    expires: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Invitation(Base):
    __tablename__ = "invitations"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    legacy: Mapped[bool]
    expires: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("accounts.id", ondelete="CASCADE"), index=True)
    documents: Mapped[list] = mapped_column(JSONB)
    messages: Mapped[list] = mapped_column(JSONB)
    updated: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Usage(Base):
    __tablename__ = "usage_limits"
    key: Mapped[str] = mapped_column(String(160), primary_key=True)
    hits: Mapped[int]
    expires: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class UploadJob(Base):
    __tablename__ = "upload_jobs"
    id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("accounts.id"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    path: Mapped[str] = mapped_column(Text)
    replace_id: Mapped[uuid.UUID | None] = mapped_column(UUID)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    attempts: Mapped[int] = mapped_column(default=0)
    available: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    result: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))


class PendingRemoval(Base):
    __tablename__ = "pending_removals"
    path: Mapped[str] = mapped_column(Text, primary_key=True)
