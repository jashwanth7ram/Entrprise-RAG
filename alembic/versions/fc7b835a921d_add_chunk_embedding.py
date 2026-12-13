"""Add an embedding to document chunks."""

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa

revision = "fc7b835a921d"
down_revision = "6c6f1e39dc1b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("document_chunks", sa.Column("embedding", Vector(1024), nullable=True))


def downgrade() -> None:
    op.drop_column("document_chunks", "embedding")
