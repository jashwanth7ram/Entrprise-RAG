from fastapi import FastAPI
from app.api.health import router as health_router
app = FastAPI(
    title="Enterprise Hybrid RAG",
    version="1.0.0"
)

app.include_router(
    router=health_router,
    prefix="/api/v1",
    tags=['Health']
)
