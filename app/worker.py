"""Postgres-backed uploads. A crashed worker releases its lock for the next worker."""
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.api.documents import cleanup_files, ingest, validate_document_type
from app.db.models import Invitation, LoginSession, PendingRemoval, UploadJob, Usage
from app.db.session import engine
from app.services.storage import local_path

logger = logging.getLogger(__name__)


def run_one():
    with Session(engine) as db:
        job = db.scalar(select(UploadJob).where(
            UploadJob.status == "pending", UploadJob.available <= func.now()
        ).order_by(UploadJob.available).limit(1).with_for_update(skip_locked=True))
        if not job:
            return False
        job.attempts += 1
        try:
            with db.begin_nested():
                path = local_path(job.path)
                with path.open("rb") as stream:
                    content_type = validate_document_type(UploadFile(stream, filename=job.filename))
                job.result = ingest(db, job.owner_id, Path(job.path), job.filename, content_type,
                                    True, job.replace_id)
                job.status = "complete"
        except Exception as exc:
            logger.warning("Upload attempt %d failed (%s)", job.attempts, type(exc).__name__)
            permanent = isinstance(exc, HTTPException) and exc.status_code < 500
            if permanent or job.attempts >= 3:
                job.status = "failed"
                job.result = {"detail": exc.detail if isinstance(exc, HTTPException) else "Upload failed. Try again."}
                db.add(PendingRemoval(path=job.path))
            job.available = datetime.now(timezone.utc) + timedelta(seconds=5 * 2 ** job.attempts)
        db.commit()
    cleanup_files()
    return True


def maintain():
    cleanup_files()
    with engine.begin() as db:
        for model in (LoginSession, Invitation, Usage):
            db.execute(delete(model).where(model.expires < func.now()))
        db.execute(delete(UploadJob).where(UploadJob.status != "pending",
                   UploadJob.available < datetime.now(timezone.utc) - timedelta(days=1)))


if __name__ == "__main__":
    next_cleanup = 0
    while True:
        if time.monotonic() >= next_cleanup:
            maintain()
            next_cleanup = time.monotonic() + 300
        if not run_one():
            time.sleep(1)
