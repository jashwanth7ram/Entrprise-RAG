"""Create a single-use invitation from the server terminal."""
import argparse
from datetime import datetime, timedelta, timezone
from secrets import token_urlsafe

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.api.auth import digest
from app.db.models import Invitation
from app.db.session import engine


def invite(legacy: bool):
    token = token_urlsafe(32)
    with Session(engine) as db:
        if legacy:
            db.execute(delete(Invitation).where(Invitation.legacy.is_(True)))
        db.add(Invitation(digest=digest(token), legacy=legacy,
                          expires=datetime.now(timezone.utc) + timedelta(hours=24)))
        db.commit()
    return token


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["invite"])
    parser.add_argument("--legacy", action="store_true", help="Claim pre-upgrade documents")
    print(invite(parser.parse_args().legacy))
