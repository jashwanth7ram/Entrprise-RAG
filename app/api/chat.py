from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import UUID

import groq
from fastapi import APIRouter, HTTPException
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)
from openai import APIError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field, StringConstraints, ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.observability import graph_config, record_counts
from app.api.auth import User, limit
from app.db.models import Conversation, Document, DocumentChunk
from app.db.session import engine
from app.services.nodes import EmbeddingConfigurationError
from app.services.search_graph import ChatConfigurationError, ChatTurn, Citation, build_search_graph

router = APIRouter()


class ChatRequest(BaseModel):
    document_id: UUID
    additional_ids: list[UUID] = Field(default_factory=list, max_length=3)
    conversation_id: UUID | None = None
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=2000
    )]
    history: list[ChatTurn] = Field(default_factory=list, max_length=3)


class ChatCitation(Citation):
    filename: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[ChatCitation]


@lru_cache(maxsize=1)
def get_chat_graph():
    return build_search_graph(hybrid=True, chat_model=settings.CHAT_MODEL)


@router.get("/chats")
def list_chats(user: User):
    with Session(engine) as db:
        names = {str(k): v for k, v in db.execute(select(Document.id, Document.filename).where(
            Document.owner_id == user.id, Document.status == "uploaded"
        ))}
        chats = db.scalars(select(Conversation).where(Conversation.owner_id == user.id)
                           .order_by(Conversation.updated.desc()).limit(100))
        return [{"id": chat.id, "documentId": chat.documents[0], "additionalIds": chat.documents[1:],
                 "filename": names[chat.documents[0]], "messages": chat.messages}
                for chat in chats if all(key in names for key in chat.documents)]


@router.delete("/chats/{chat_id}", status_code=204)
def delete_chat(chat_id: UUID, user: User):
    with engine.begin() as db:
        db.execute(delete(Conversation).where(Conversation.owner_id == user.id, Conversation.id == chat_id))


def selected_files(db, ids, owner_id, *, lock=False):
    query = select(Document).where(
        Document.id.in_(ids), Document.owner_id == owner_id, Document.status == "uploaded"
    )
    docs = db.scalars(query.with_for_update(read=True) if lock else query).all()
    if len(docs) != len(ids):
        raise HTTPException(404, "Document not found.")
    return {str(doc.id): doc for doc in docs}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, user: User):
    ids = [request.document_id, *request.additional_ids]
    keys = list(map(str, ids))
    limit(f"minute:{user.id}", settings.CHAT_PER_MINUTE, 60)
    limit(f"daily:{user.id}", settings.CHAT_PER_DAY)
    history = request.history
    prior_count = 0
    try:
        with Session(engine) as session:
            docs = selected_files(session, ids, user.id)
            ready = set(session.scalars(select(DocumentChunk.document_id).where(
                DocumentChunk.document_id.in_(ids), DocumentChunk.embedding.is_not(None)
            ).distinct()))
            for document in docs.values():
                if document.id not in ready:
                    detail = ("Upload this file again to prepare it for chat."
                              if Path(document.storage_path).is_file() else
                              "The saved file is missing. Upload it again to ask a question.")
                    raise HTTPException(409, detail)
            if request.conversation_id:
                saved = session.get(Conversation, request.conversation_id)
                if saved and (saved.owner_id != user.id or saved.documents != keys):
                    raise HTTPException(404, "Chat not found.")
                messages = saved.messages if saved else []
                prior_count = len(messages)
                history = [ChatTurn(question=m["question"], answer=m["answer"][:3000]) for m in messages[-3:]]

        result = get_chat_graph().invoke({
            "question": request.question, "document_id": keys[0], "additional_ids": keys[1:],
            "history": history,
        }, config=graph_config("hybrid_rag"))
        with Session(engine) as db:
            docs = selected_files(db, ids, user.id, lock=True)
            if any(c["document_id"] not in docs for c in result["citations"]):
                raise HTTPException(502, "Could not verify the citation.")
            response = ChatResponse(answer=result["answer"], citations=[
                ChatCitation(**c, filename=docs[c["document_id"]].filename) for c in result["citations"]
            ])
            if request.conversation_id:
                saved = db.get(Conversation, request.conversation_id, with_for_update=True)
                if saved and (saved.owner_id != user.id or saved.documents != keys):
                    raise HTTPException(404, "Chat not found.")
                if (len(saved.messages) if saved else 0) != prior_count:
                    raise HTTPException(409, "Chat changed. Refresh and try again.")
                if not saved:
                    saved = Conversation(id=request.conversation_id, owner_id=user.id, documents=keys, messages=[])
                    db.add(saved)
                saved.messages = [*saved.messages, {"question": request.question, **response.model_dump()}]
                saved.updated = func.now()
                db.commit()
        record_counts(
            retrieved_chunks=len(result["matches"]), citations=len(result["citations"]),
            abstained=int(not result["citations"]), follow_up=int(bool(history)),
        )
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="The document database is unavailable.") from exc
    except (ChatConfigurationError, EmbeddingConfigurationError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (groq.APITimeoutError, APITimeoutError, ModelTimeoutError) as exc:
        raise HTTPException(status_code=504, detail="The model took too long to respond.") from exc
    except RateLimitError as exc:
        detail = (
            "OpenRouter's daily embedding quota is exhausted. Try again after it resets."
            if "free-models-per-day" in str(exc)
            else "OpenRouter is limiting embedding requests. Try again shortly."
        )
        raise HTTPException(status_code=503, detail=detail) from exc
    except (groq.RateLimitError, ModelRateLimitError) as exc:
        raise HTTPException(status_code=503, detail="Groq is busy. Try again shortly.") from exc
    except (
        groq.AuthenticationError, groq.PermissionDeniedError, groq.NotFoundError,
        ModelAuthenticationError, ModelNotFoundError,
    ) as exc:
        raise HTTPException(status_code=503, detail="Check the Groq API key and chat model settings.") from exc
    except groq.APIError as exc:
        raise HTTPException(status_code=502, detail="Groq could not complete the request.") from exc
    except APIError as exc:
        if getattr(exc, "status_code", None) == 402:
            raise HTTPException(status_code=503, detail="The model provider has insufficient credits.") from exc
        raise HTTPException(status_code=502, detail="The model provider could not complete the request.") from exc
    except (OutputParserException, ValidationError) as exc:
        raise HTTPException(status_code=502, detail="The model returned an unreadable answer.") from exc

    return response
