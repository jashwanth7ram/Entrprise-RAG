from datetime import datetime, timedelta, timezone
from hashlib import sha256
from secrets import token_urlsafe
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pwdlib import PasswordHash
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Account, Document, Invitation, LoginSession, Usage
from app.db.session import engine

router = APIRouter(prefix="/auth")
passwords = PasswordHash.recommended()
dummy_hash = passwords.hash(token_urlsafe())
COOKIE = "folio_session"


def digest(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def limit(key: str, maximum: int, seconds: int = 86400):
    now = int(datetime.now(timezone.utc).timestamp())
    window = now // seconds
    expires = datetime.fromtimestamp((window + 1) * seconds, timezone.utc)
    stmt = insert(Usage).values(key=f"{key}:{window}", hits=1, expires=expires)
    with engine.begin() as connection:
        hits = connection.scalar(stmt.on_conflict_do_update(
            index_elements=[Usage.key], set_={"hits": Usage.hits + 1}
        ).returning(Usage.hits))
    if hits > maximum:
        raise HTTPException(429, "Usage limit reached. Try again later.",
                            headers={"Retry-After": str(int(expires.timestamp()) - now)})


def current_account(request: Request) -> Account:
    token = request.cookies.get(COOKIE)
    if token:
        with Session(engine) as db:
            account = db.scalar(select(Account).join(LoginSession).where(
                LoginSession.digest == digest(token),
                LoginSession.expires > datetime.now(timezone.utc),
            ))
            if account:
                return account
    raise HTTPException(401, "Sign in to continue.")


User = Annotated[Account, Depends(current_account)]


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{3,64}$")
    password: SecretStr = Field(min_length=12, max_length=128)
    invitation: SecretStr | None = Field(default=None, max_length=128)


def start_session(db, user, response, request):
    token = token_urlsafe(32)
    old = request.cookies.get(COOKIE)
    if old:
        db.execute(delete(LoginSession).where(LoginSession.digest == digest(old)))
    db.add(LoginSession(digest=digest(token), account_id=user.id,
                        expires=datetime.now(timezone.utc) + timedelta(days=7)))
    username = user.username
    db.commit()
    response.set_cookie(COOKIE, token, max_age=604800, httponly=True,
                        secure=settings.SECURE_COOKIES, samesite="strict")
    return {"username": username}


@router.post("/register", status_code=201)
def register(data: Credentials, request: Request, response: Response):
    limit(f"register:{request.client.host}", 10, 600)
    with Session(engine) as db:
        invitation = None
        if data.invitation:
            invitation = db.get(Invitation, digest(data.invitation.get_secret_value()), with_for_update=True)
            if not invitation or invitation.expires <= datetime.now(timezone.utc):
                raise HTTPException(403, "This invitation is invalid or expired.")
            db.delete(invitation)
        elif not settings.ALLOW_REGISTRATION:
            raise HTTPException(403, "An invitation is required.")
        username = data.username.lower()
        account_id = db.scalar(insert(Account).values(
            username=username, password_hash=passwords.hash(data.password.get_secret_value())
        ).on_conflict_do_nothing().returning(Account.id))
        if not account_id:
            raise HTTPException(409, "Choose another username.")
        if invitation and invitation.legacy:
            db.execute(update(Document).where(Document.owner_id.is_(None)).values(owner_id=account_id))
        return start_session(db, db.get(Account, account_id), response, request)


@router.post("/login")
def login(data: Credentials, request: Request, response: Response):
    limit(f"login:{request.client.host}", 20, 300)
    with Session(engine) as db:
        user = db.scalar(select(Account).where(Account.username == data.username.lower()))
        if not passwords.verify(data.password.get_secret_value(), user.password_hash if user else dummy_hash) or not user:
            raise HTTPException(401, "Check your username and password.")
        return start_session(db, user, response, request)


@router.post("/logout")
def logout(request: Request, response: Response):
    with engine.begin() as connection:
        connection.execute(delete(LoginSession).where(
            LoginSession.digest == digest(request.cookies.get(COOKIE, ""))
        ))
    response.delete_cookie(COOKIE)
    return {"signed_out": True}


@router.get("/me")
def me(user: User):
    return {"username": user.username}
