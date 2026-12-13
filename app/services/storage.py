"""Local staging and optional private, encrypted object storage."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
from fastapi import HTTPException

from app.core.config import settings


def local_path(path: str):
    resolved = Path(path).resolve()
    if resolved.parent != Path("uploads").resolve():
        raise ValueError("Invalid document path")
    return resolved


def bucket():
    return boto3.client("s3", region_name=settings.AWS_REGION)


def store(path: Path) -> str:
    if not settings.S3_BUCKET:
        return str(path)
    key = f"originals/{path.name}"
    with path.open("rb") as stream:
        bucket().put_object(Bucket=settings.S3_BUCKET, Key=key, Body=stream, ServerSideEncryption="AES256")
    return f"s3://{settings.S3_BUCKET}/{key}"


def object_key(path: str):
    prefix = f"s3://{settings.S3_BUCKET}/originals/"
    if not settings.S3_BUCKET or not path.startswith(prefix):
        raise ValueError("Document bucket is unavailable")
    return path.removeprefix(f"s3://{settings.S3_BUCKET}/")


def remove(path: str):
    if path.startswith("s3://"):
        bucket().delete_object(Bucket=settings.S3_BUCKET, Key=object_key(path))
    else:
        local_path(path).unlink(missing_ok=True)


@contextmanager
def original(path: str):
    if path.startswith("s3://"):
        with TemporaryDirectory() as folder:
            pdf = Path(folder) / "file.pdf"
            bucket().download_file(settings.S3_BUCKET, object_key(path), str(pdf))
            yield pdf
    else:
        pdf = local_path(path)
        if not pdf.is_file():
            raise HTTPException(404, "The original PDF is unavailable.")
        yield pdf
