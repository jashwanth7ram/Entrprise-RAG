"""Create private local backups and verify that each can be restored on this host."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tarfile
from uuid import uuid4

from sqlalchemy import create_engine

from app.core.config import settings
from app.db.session import engine


def pg(program, *args, **options):
    options.setdefault("stdin", subprocess.DEVNULL)
    subprocess.run(["sudo", "-n", "docker", "exec", "-i", "rag_postgres",
                    program, "-U", settings.POSTGRES_USER, *args], check=True, **options)


def check_restore(folder):
    name = "folio_restore_" + uuid4().hex
    pg("createdb", name)
    restored = create_engine(settings.database_url.set(database=name))
    try:
        with (folder / "data.dump").open("rb") as data:
            pg("pg_restore", "--exit-on-error", "--no-owner", "-d", name, stdin=data)
        with restored.connect() as db, tarfile.open(folder / "uploads.tar.gz") as archive:
            count = db.exec_driver_sql("SELECT count(*) FROM document_chunks").scalar_one()
            paths = db.exec_driver_sql("SELECT storage_path FROM documents").scalars().all()
            originals = set(archive.getnames())
            if any(path not in originals for path in paths):
                raise RuntimeError("Snapshot is missing original files")
            for item in archive:
                if item.isfile():
                    with archive.extractfile(item) as stream:
                        while stream.read(1024 * 1024):
                            pass
            print(f"Verified restore of {len(paths)} documents and {count} chunks")
    finally:
        restored.dispose()
        pg("dropdb", name)


def backup():
    if settings.S3_BUCKET:
        raise RuntimeError("This backup procedure requires local uploads.")
    root = Path.home() / "folio-backups"
    root.mkdir(mode=0o700, exist_ok=True)
    target = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    partial = target.with_suffix(".pending")
    partial.mkdir(mode=0o700)
    with engine.begin() as db:
        # Keep committed files consistent while allowing document reads.
        db.exec_driver_sql("LOCK TABLE documents, upload_jobs, pending_removals IN SHARE MODE")
        with (partial / "data.dump").open("xb") as stream:
            pg("pg_dump", "-Fc", "-d", settings.POSTGRES_DB, stdout=stream)
        with tarfile.open(partial / "uploads.tar.gz", "w:gz") as archive:
            archive.add("uploads")
    check_restore(partial)
    partial.rename(target)
    print(f"Saved {target}")
    for expired in sorted(root.glob("????????T??????Z"))[:-7]:
        if expired.is_dir() and not expired.is_symlink() and (expired / "data.dump").is_file():
            shutil.rmtree(expired)


if __name__ == "__main__":
    backup()
