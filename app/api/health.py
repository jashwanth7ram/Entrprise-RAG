
from fastapi import APIRouter, HTTPException
from app.db.session import check_database

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "enterprise-hybrid-rag"
    }


@router.get("/ready")
def readiness_check():
    if not check_database():
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable"
        )

    return {
        "status": "ready",
        "database": "connected"
    }
