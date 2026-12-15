from pathlib import Path
from typing import List
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    APP_NAME: str = "Toko Roti DimoDali - AI Microservice API"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"

    INTERNAL_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODEL: str = "gemini-2.5-flash-lite"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    GEMINI_TEMPERATURE: float = 0.25
    GEMINI_MAX_OUTPUT_TOKENS: int = 512
    GEMINI_MAX_RETRIES: int = 2

    CHROMA_DB_PATH: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "dimodali_menu_catalog"
    CATALOG_PATH: str = "./data/menu_catalog.json"
    RAG_TOP_K_PRODUCT: int = 6
    RAG_TOP_K_PACKAGE: int = 25
    RAG_MAX_HISTORY_TURNS: int = 4
    RAG_AUTO_BUILD_ON_EMPTY: bool = True

    MODEL_DIR: str = "./app/models"
    SENTIMENT_VECTORIZER_FILENAME: str = "sentiment_vectorizer.pkl"
    SENTIMENT_CLASSIFIER_FILENAME: str = "sentiment_classifier.pkl"

    WHATSAPP_ADMIN_NUMBER: str = "6285235234052"
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:5000,http://localhost:5173"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def validate_production_secrets(self) -> "Settings":
        if self.APP_ENV.strip().lower() == "production" and not self.INTERNAL_API_KEY.strip():
            raise ValueError(
                "INTERNAL_API_KEY wajib diset melalui environment variable saat APP_ENV=production."
            )
        return self

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def resolved_chroma_path(self) -> Path:
        path = Path(self.CHROMA_DB_PATH)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def resolved_catalog_path(self) -> Path:
        path = Path(self.CATALOG_PATH)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def resolved_model_dir(self) -> Path:
        path = Path(self.MODEL_DIR)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


settings = Settings()
