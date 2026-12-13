# Private EC2 operations

The API binds to loopback on the Ubuntu host. The worker uses the same virtual environment, database, document directory and local-only settings. These units override open registration, the S3 bucket and paid embeddings. They expect an existing Folio installation in `/home/ubuntu/folio` with a protected `.env`, a running Compose database and `uploads/`. Python 3.12 with venv, Docker Compose, English Tesseract and sudo access are required.

## Connect and create the first account

Run the tunnel on your laptop with your own host and key. Leave the terminal open. Open [Folio](http://127.0.0.1:8013) in the browser.

```bash
ssh -i /path/to/key.pem -N -L 127.0.0.1:8013:127.0.0.1:8012 ubuntu@HOST
```

In a separate EC2 shell run the following once. Treat the resulting invitation as a password and paste it only into **Use an invitation**. The account created with this code claims previously unassigned files. A new legacy invitation invalidates an unused one.

```bash
cd ~/folio
.venv/bin/python -m app.manage invite --legacy
```

For another user omit `--legacy`. Each invitation expires after 24 hours and works once. Login lasts seven days. Browser-only history from earlier releases stays in that browser and is never imported into an account automatically.

## Upgrade

On the development machine, after tests pass, run the following. The second command sends the compiled release through SSH. It leaves the server's environment file on the server.

```bash
npm --prefix frontend ci
bash deploy/package.sh
ssh -i /path/to/key.pem ubuntu@HOST 'set -eu; stage=$(mktemp -d "$HOME/folio-stage.XXXXXXXX"); cd "$stage"; tar -xzf -; bash deploy/upgrade.sh' < folio-release.tar.gz
```

Each upgrade stages dependencies and the local reranker first. It stops the API and worker, saves a private copy of the previous release, database and originals under `~/folio-rollback-*`, verifies the database restore, migrates and checks readiness. Keep the rollback directory private. It includes the old environment. Clean up obsolete release directories and virtual environments after checking disk use.

GitHub Actions tests pushes and pull requests and builds an artifact. Manual deployment is restricted to the main branch. Configure the protected `private-ec2` environment with an approver, the hostname in `FOLIO_HOST`, a dedicated deployment key in `FOLIO_DEPLOY_KEY`, and a verified SSH host entry in `FOLIO_KNOWN_HOSTS` before using the optional dispatch. The runner needs SSH access. Keep SSH restricted to trusted addresses. Use the laptop deployment when only your own IP is allowed.

## Backups and recovery

```bash
sudo systemctl status folio folio-worker --no-pager
sudo systemctl list-timers folio-backup.timer
sudo systemctl start folio-backup
sudo journalctl -u folio-backup -n 15 --no-pager
```

The timer runs daily at 02:30 UTC. The seven most recent successful snapshots live under `~/folio-backups`. Each snapshot includes a PostgreSQL custom dump and an archive of originals and queued uploads. A temporary database restore checks the dump and file references before rotation. These backups share the EC2 disk. Losing the disk can lose every copy. Monitor free space. Keep a separate protected copy of the configuration and any snapshots you wish to preserve off-host.

To rehearse recovery on the same private server without changing the live database, substitute the timestamp.

```bash
cd ~/folio
.venv/bin/python -c 'from deploy.backup import check_restore; from pathlib import Path; check_restore(Path.home() / "folio-backups" / "TIMESTAMP")'
```

For actual recovery stop both services and the timer. Preserve the failed state. Restore the verified dump into a new empty database with `pg_restore --exit-on-error --no-owner`, extract the matching originals in a separate directory and point a matching application release at that database and uploads directory. Validate counts and sign-in privately before switching traffic. Invalidate restored sessions and invitations. For a pre-account rollback use the saved old unit and application only on loopback, since that version has no login. Never run the old app against the multi-user database.
