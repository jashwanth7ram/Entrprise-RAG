from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler

from app.api.auth import router as auth_router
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
app.include_router(auth_router, prefix="/api/v1", tags=["Account"])


@app.middleware("http")
async def same_origin(request, call_next):
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD"} and origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail": "Use Folio from the same origin."}, status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    if request.url.path.startswith("/api/v1/auth/"):
        return JSONResponse({"detail": "Use a 3–64 character username and a 12–128 character password."},
                            status_code=422)
    return await request_validation_exception_handler(request, exc)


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
