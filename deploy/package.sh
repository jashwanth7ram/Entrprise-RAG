#!/usr/bin/env bash
set -euo pipefail
npm --prefix frontend run build
test -s frontend/dist/index.html
COPYFILE_DISABLE=1 tar --format=ustar --exclude=__pycache__ --exclude='*.pyc' -czf folio-release.tar.gz \
  alembic alembic.ini app deploy frontend/dist docker-compose.yml requirements.txt .env.example README.md
