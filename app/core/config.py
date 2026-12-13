from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

EMBEDDING_DIMENSIONS = 1024


class Settings(BaseSettings):
    POSTGRES_DB: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    OPENROUTER_API_KEY: SecretStr | None = None
    OPENROUTER_PAID_EMBEDDINGS: bool = False
    GROQ_API_KEY: SecretStr | None = None
    GOOGLE_API_KEY: SecretStr | None = None
    GEMINI_API_KEY: SecretStr | None = None
    CHAT_MODEL: str = "openai/gpt-oss-20b"
    CHAT_ARCHITECTURE: Literal["evidence_first", "verified_draft"] = "verified_draft"
    EVAL_MODEL: str = "gemini-3.5-flash-lite"
    LANGFUSE_ENABLED: bool = True
    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    LANGFUSE_SECRET_KEY: SecretStr | None = None
    LANGFUSE_BASE_URL: str | None = None
    CHAT_MAX_OUTPUT_TOKENS: int = Field(default=5000, gt=0)
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150

    SECURE_COOKIES: bool = False
    ALLOW_REGISTRATION: bool = False
    CHAT_PER_MINUTE: int = Field(15, ge=1)
    CHAT_PER_DAY: int = Field(100, ge=1)
    UPLOADS_PER_DAY: int = Field(25, ge=1)
    MAX_ACCOUNT_MIB: int = Field(256, ge=1)
    S3_BUCKET: str = ""
    AWS_REGION: str = "ap-south-1"
    RERANK: bool = True
    OCR_ENABLED: bool = True
    MAX_PAGES: int = Field(150, ge=1)
    MAX_CHUNKS: int = Field(500, ge=1)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @property
    def database_url(self):
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB
        )


settings = Settings()
