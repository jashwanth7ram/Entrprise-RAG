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
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.observability import graph_config, record_counts
from app.db.models import Document, DocumentChunk
from app.db.session import engine
from app.services.nodes import EmbeddingConfigurationError
from app.services.search_graph import ChatConfigurationError, ChatTurn, Citation, build_search_graph

router = APIRouter()


class ChatRequest(BaseModel):
    document_id: UUID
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


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        with Session(engine) as session:
            document = session.get(Document, request.document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            filename = document.filename
            has_embeddings = session.scalar(select(
                select(DocumentChunk.id).where(
                    DocumentChunk.document_id == request.document_id,
                    DocumentChunk.embedding.is_not(None),
                ).exists()
            ))
            if not has_embeddings:
                detail = (
                    "Upload this file again to prepare it for chat."
                    if Path(document.storage_path).is_file()
                    else "The saved file is missing. Upload it again to ask a question."
                )
                raise HTTPException(status_code=409, detail=detail)

        result = get_chat_graph().invoke({
            "question": request.question,
            "document_id": str(request.document_id),
            "history": request.history,
        }, config=graph_config("hybrid_rag"))
        record_counts(
            retrieved_chunks=len(result["matches"]), citations=len(result["citations"]),
            abstained=int(not result["citations"]), follow_up=int(bool(request.history)),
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

    return ChatResponse(
        answer=result["answer"],
        citations=[ChatCitation(**citation, filename=filename) for citation in result["citations"]],
    )
