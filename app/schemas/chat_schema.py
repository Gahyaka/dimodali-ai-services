from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar
from pydantic import BaseModel, Field, field_validator

T = TypeVar("T")


def _require_non_blank(value: str, label: str) -> str:
    """Strip outer whitespace and reject blank-only strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} tidak boleh kosong atau hanya berisi spasi.")
    return cleaned


# --- Standard Wrapper (Sesuai API Contract Bagian 3) ---
class StandardResponse(BaseModel, Generic[T]):
    success: bool = True
    status_code: int = 200
    message: str
    data: T


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    success: bool = False
    status_code: int
    error: ErrorDetail


# --- Endpoint 1: Health Check ---
class HealthData(BaseModel):
    status: str = "UP"
    version: str
    rag_chroma_ready: bool
    intent_model_ready: bool
    sentiment_model_ready: bool = False


# --- Endpoint 2: Intent Classification ---
class IntentClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, description="Teks masukan pengguna")

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        return _require_non_blank(value, "Teks masukan")


class IntentClassifyData(BaseModel):
    intent: str
    confidence: float
    probabilities: Dict[str, float]


# --- Endpoint 3: Chatbot RAG Assistant ---
class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100, description="Identifier unik sesi obrolan")
    message: str = Field(..., min_length=1, max_length=1000, description="Pesan terbaru pengguna")
    history: List[ChatHistoryItem] = Field(default_factory=list, max_length=20)

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "demo-01",
                "message": "Ada varian menu apa saja yang dijual di DimoDali?",
                "history": [],
            }
        }
    }

    @field_validator("session_id")
    @classmethod
    def validate_non_blank_session_id(cls, value: str) -> str:
        return _require_non_blank(value, "Session ID")

    @field_validator("message")
    @classmethod
    def validate_non_blank_message(cls, value: str) -> str:
        return _require_non_blank(value, "Pesan")


class ChatAction(BaseModel):
    type: Literal["wa_redirect"] = "wa_redirect"
    url: str


class ChatData(BaseModel):
    reply: str
    detected_intent: str
    confidence: float
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    action: Optional[ChatAction] = None


# --- Endpoint 4: Sentiment Classification ---
class SentimentClassifyRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Teks ulasan atau testimoni pelanggan",
    )

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        return _require_non_blank(value, "Teks ulasan")


class SentimentClassifyData(BaseModel):
    sentiment: Literal["positif", "negatif"]
    confidence: float
    probabilities: Dict[str, float]
