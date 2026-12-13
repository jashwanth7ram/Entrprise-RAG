"""Private workspaces, versions, queued processing and cosine HNSW."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "401a1e89f12c"
down_revision = "fc7b835a921d"


def upgrade():
    op.create_table("accounts",
        sa.Column("id", sa.UUID, primary_key=True),
        sa.Column("username", sa.String(64), unique=True, nullable=False),
        sa.Column("password_hash", sa.Text, nullable=False))
    op.create_table("login_sessions",
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("account_id", sa.UUID, sa.ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires", sa.DateTime(timezone=True), nullable=False))
    op.create_table("invitations",
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("legacy", sa.Boolean, nullable=False),
        sa.Column("expires", sa.DateTime(timezone=True), nullable=False))
    op.create_table("conversations",
        sa.Column("id", sa.UUID, primary_key=True),
        sa.Column("owner_id", sa.UUID, sa.ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("documents", JSONB, nullable=False), sa.Column("messages", JSONB, nullable=False),
        sa.Column("updated", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("usage_limits",
        sa.Column("key", sa.String(160), primary_key=True),
        sa.Column("hits", sa.Integer, nullable=False),
        sa.Column("expires", sa.DateTime(timezone=True), index=True, nullable=False))
    op.create_table("upload_jobs",
        sa.Column("id", sa.UUID, primary_key=True),
        sa.Column("owner_id", sa.UUID, sa.ForeignKey("accounts.id"), nullable=False, index=True),
        sa.Column("filename", sa.String(255), nullable=False), sa.Column("path", sa.Text, nullable=False),
        sa.Column("replace_id", sa.UUID), sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("available", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("result", JSONB))
    op.create_table("pending_removals", sa.Column("path", sa.Text, primary_key=True))
    op.add_column("documents", sa.Column("owner_id", sa.UUID, sa.ForeignKey("accounts.id")))
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    op.add_column("documents", sa.Column("series_id", sa.UUID))
    op.execute("UPDATE documents SET series_id = id")
    op.alter_column("documents", "series_id", nullable=False)
    op.add_column("documents", sa.Column("version", sa.Integer, server_default="1", nullable=False))
    op.create_unique_constraint("uq_document_version", "documents", ["series_id", "version"])
    op.drop_constraint("documents_checksum_key", "documents", type_="unique")
    op.create_index("uq_owner_checksum", "documents", ["owner_id", "checksum"], unique=True,
                    postgresql_where=sa.text("status = 'uploaded'"))
    op.drop_constraint("document_chunks_document_id_fkey", "document_chunks", type_="foreignkey")
    op.create_foreign_key("document_chunks_document_id_fkey", "document_chunks", "documents",
                          ["document_id"], ["id"], ondelete="CASCADE")
    op.execute("CREATE INDEX IF NOT EXISTS ix_chunks_cosine ON document_chunks "
               "USING hnsw (embedding vector_cosine_ops)")


def downgrade():
    # A schema downgrade would expose user data to the single-user application.
    raise RuntimeError("Restore the pre-upgrade snapshot to roll back this migration.")
