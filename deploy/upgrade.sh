#!/usr/bin/env bash
# Run as ubuntu on the existing private EC2 host. The archive contains no secrets.
set -euo pipefail
umask 077
live="$HOME/folio"
stage="$(pwd)"
test "$stage" != "$live"
test -f "$stage/frontend/dist/index.html"
test -f "$live/.env"
test -d "$live/uploads"
test ! -e "$stage/uploads"
exec 8>"$HOME/.folio-deploy.lock"
flock -n 8
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
previous="$HOME/folio-rollback-$stamp"
mkdir -m 700 "$previous"
cp "$live/.env" .env
chmod 600 .env
export OPENROUTER_PAID_EMBEDDINGS=false ALLOW_REGISTRATION=false S3_BUCKET=
runtime="${FOLIO_RUNTIME:-$HOME/folio-runtime/$stamp}"
if ! test -x "$runtime/bin/python"; then python3 -m venv "$runtime"; fi
ln -s "$runtime" .venv
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m pip check
tesseract --list-langs 2>/dev/null | grep -qx eng
.venv/bin/python -c 'from app.main import app; from app.services.search_graph import reranker; reranker()'
.venv/bin/python -m alembic current
sudo -n systemctl cat folio > "$previous/old-unit.txt"
recover_old_app() {
    echo "Upgrade stopped before the switch. Starting the previous release." >&2
    sudo -n systemctl start folio
    for unit in folio-worker.service folio-backup.timer; do
        if sudo -n systemctl is-enabled --quiet "$unit"; then sudo -n systemctl start "$unit"; fi
    done
}
trap recover_old_app ERR
sudo -n systemctl stop folio-backup.timer 2>/dev/null || true
sudo -n systemctl stop folio-worker 2>/dev/null || true
sudo -n systemctl stop folio
# Archive the previous application and database before applying any schema change.
(cd "$live"; tar --exclude=.venv --exclude=.cache --exclude=uploads -czf "$previous/application.tar.gz" .)
(cd "$live"; sudo -n docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc') > "$previous/data.dump"
tar -C "$live" -czf "$previous/uploads.tar.gz" uploads
.venv/bin/python -c 'from deploy.backup import check_restore; import sys, pathlib; check_restore(pathlib.Path(sys.argv[1]))' "$previous"
.venv/bin/python -m alembic upgrade head
trap 'echo "Database upgraded. Check $previous and the deployment guide before restarting." >&2' ERR
mv "$live" "$previous/old"
mv "$stage" "$live"
mv "$previous/old/uploads" "$live/uploads"
cd "$live"
sudo -n install -m 644 deploy/folio*.service deploy/folio-backup.timer /etc/systemd/system/
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now folio.service folio-worker.service folio-backup.timer
curl -fsS --retry 25 --retry-connrefused --retry-delay 2 http://127.0.0.1:8012/api/v1/ready
test "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8012/api/v1/documents)" = 401
sudo -n systemctl is-active folio-worker folio-backup.timer
echo "Private release is ready. Rollback copy in $previous"
