from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.documents import router as document_router
from app.core.observability import lifespan, trace_request

app = FastAPI(
    title="Enterprise Hybrid RAG",
    lifespan=lifespan,
    version="1.0.0"
)
app.middleware("http")(trace_request)

app.include_router(
    router=health_router,
    prefix="/api/v1",
    tags=['Health']
)
app.include_router(
    router=document_router,
    prefix="/api/v1",
    tags=['Documents']
)

app.include_router(chat_router, prefix="/api/v1", tags=["Chat"])

frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=frontend / "assets", check_dir=False), name="assets")


@app.get("/", include_in_schema=False)
def chat_interface():
    index = frontend / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=503, detail="Build the chat UI with npm --prefix frontend run build.")
    return FileResponse(index)
